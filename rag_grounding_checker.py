#!/usr/bin/env python3
"""rag-grounding-checker — is this RAG answer actually supported by its sources?

Pure Python standard library. No API keys, no network, no embeddings.

Input JSON shape:
{
  "answer": "Cleaning costs Rs 3,000 [S1]. We are open on Sundays [S2].",
  "sources": [{"id": "S1", "text": "Teeth cleaning costs Rs 3,000."},
              {"id": "S2", "text": "Open Monday to Saturday."}]
}

How it works (deliberately transparent, not a judge model):
- The answer is split into claim sentences.
- Each claim's content words are checked for overlap with its cited source
  (or all sources when uncited).
- Every number in a claim must appear in the supporting source text —
  invented prices/dates are the classic RAG failure.
- Citation coverage = share of claims carrying a [Sx] marker that exists.
- An honest abstention ("I don't know / not in the documents") with no
  factual claims scores as grounded, because abstaining beats inventing.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are",
    "was", "were", "be", "been", "it", "its", "this", "that", "with", "as",
    "at", "by", "from", "we", "you", "your", "our", "i", "they", "he", "she",
    "can", "will", "would", "should", "do", "does", "did", "have", "has",
    "had", "not", "no", "yes", "if", "but", "so", "than", "then", "there",
    "here", "what", "when", "where", "which", "who", "how", "all", "any",
    "per", "via", "into", "about", "over", "under", "more", "most", "also",
}
ABSTENTION_PHRASES = (
    "i don't know", "i do not know", "not in the documents",
    "not mentioned", "no information", "cannot find", "can't find",
    "not available in", "insufficient information", "does not say",
    "doesn't say", "not specified",
)
CITATION_RE = re.compile(r"\[([A-Za-z0-9_-]+)\]")
NUMBER_RE = re.compile(r"\d[\d,]*\.?\d*")
WORD_RE = re.compile(r"[a-z0-9]+")
SUPPORT_THRESHOLD = 0.45  # share of claim content words found in support text


def content_words(text):
    return [w for w in WORD_RE.findall(text.lower()) if w not in STOPWORDS and len(w) > 2]


def split_claims(answer):
    text = answer.strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def _numbers(text):
    return {n.replace(",", "").rstrip(".") for n in NUMBER_RE.findall(text)}


@dataclass
class ClaimResult:
    claim: str
    citations: list = field(default_factory=list)
    supported: bool = False
    overlap: float = 0.0
    missing_numbers: list = field(default_factory=list)
    unknown_citations: list = field(default_factory=list)
    abstention: bool = False


@dataclass
class GroundingReport:
    verdict: str
    score: int
    claims: list = field(default_factory=list)
    citation_coverage: float = 0.0
    unsupported_claims: list = field(default_factory=list)
    reasons: list = field(default_factory=list)

    def to_dict(self):
        return {
            "verdict": self.verdict,
            "grounding_score": self.score,
            "citation_coverage_pct": round(self.citation_coverage, 1),
            "claims": [
                {
                    "claim": c.claim,
                    "citations": c.citations,
                    "supported": c.supported,
                    "word_overlap": round(c.overlap, 2),
                    "missing_numbers": c.missing_numbers,
                    "unknown_citations": c.unknown_citations,
                    "abstention": c.abstention,
                }
                for c in self.claims
            ],
            "unsupported_claims": self.unsupported_claims,
            "reasons": self.reasons,
        }


def check_grounding(answer, sources):
    """sources: list of {'id': ..., 'text': ...}. Returns GroundingReport."""
    if not isinstance(sources, list):
        raise ValueError("sources must be a list of {'id', 'text'} objects")
    source_map = {}
    for src in sources:
        if not isinstance(src, dict) or "id" not in src or "text" not in src:
            raise ValueError(f"each source needs 'id' and 'text': {src!r}")
        source_map[str(src["id"])] = str(src["text"])
    all_source_text = " ".join(source_map.values())

    claims = []
    for raw in split_claims(answer or ""):
        citations = CITATION_RE.findall(raw)
        clean = CITATION_RE.sub("", raw).strip()
        lowered = clean.lower()
        abstention = any(p in lowered for p in ABSTENTION_PHRASES)
        unknown = [c for c in citations if c not in source_map]
        known = [c for c in citations if c in source_map]
        support_text = " ".join(source_map[c] for c in known) if known else all_source_text
        words = content_words(clean)
        support_words = set(content_words(support_text))
        overlap = (sum(1 for w in words if w in support_words) / len(words)) if words else 1.0
        missing_numbers = sorted(_numbers(clean) - _numbers(support_text))
        supported = abstention or (overlap >= SUPPORT_THRESHOLD and not missing_numbers
                                   and not unknown)
        claims.append(ClaimResult(claim=clean, citations=citations, supported=supported,
                                  overlap=overlap, missing_numbers=missing_numbers,
                                  unknown_citations=unknown, abstention=abstention))

    factual = [c for c in claims if not c.abstention]
    unsupported = [c.claim for c in factual if not c.supported]
    cited = [c for c in factual if c.citations and not c.unknown_citations]
    coverage = 100.0 * len(cited) / len(factual) if factual else 100.0

    if not claims:
        return GroundingReport("REVIEW", 0, claims, 0.0, [],
                               ["empty answer — nothing to check"])
    if not factual:
        return GroundingReport("GROUNDED", 100, claims, coverage, [],
                               ["answer abstains instead of inventing — correct behaviour"])
    supported_ratio = (len(factual) - len(unsupported)) / len(factual)
    score = round(100 * (0.75 * supported_ratio + 0.25 * coverage / 100.0))
    reasons = []
    if unsupported:
        reasons.append(f"{len(unsupported)} of {len(factual)} claim(s) not supported by sources")
    invented = [n for c in factual for n in c.missing_numbers]
    if invented:
        reasons.append("number(s) not found in sources: " + ", ".join(sorted(set(invented))))
    if coverage < 100:
        reasons.append(f"citation coverage {coverage:.0f}% — every claim should cite a source")
    if not reasons:
        reasons.append("every claim is supported and cited")
    if score >= 85 and not unsupported:
        verdict = "GROUNDED"
    elif score >= 55:
        verdict = "REVIEW"
    else:
        verdict = "UNSUPPORTED"
    return GroundingReport(verdict, score, claims, coverage, unsupported, reasons)


def render_markdown(report):
    d = report.to_dict()
    lines = [f"## Grounding verdict: {d['verdict']} (score {d['grounding_score']}/100)",
             "", f"- Citation coverage: {d['citation_coverage_pct']}%", "", "### Why"]
    lines += [f"- {r}" for r in d["reasons"]]
    lines += ["", "### Claims"]
    for c in d["claims"]:
        mark = "OK " if c["supported"] else "BAD"
        lines.append(f"- [{mark}] {c['claim']} (overlap {c['word_overlap']}, "
                     f"citations {c['citations'] or 'none'})")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check a RAG answer against its sources.")
    parser.add_argument("file", help="JSON file with 'answer' and 'sources'")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    with open(args.file, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or "answer" not in data or "sources" not in data:
        parser.error("input JSON must have 'answer' and 'sources' keys")
    report = check_grounding(data["answer"], data["sources"])
    print(json.dumps(report.to_dict(), indent=2) if args.json else render_markdown(report))
    return {"GROUNDED": 0, "REVIEW": 1, "UNSUPPORTED": 2}[report.verdict]


if __name__ == "__main__":
    sys.exit(main())
