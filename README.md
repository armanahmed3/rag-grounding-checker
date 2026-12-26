# rag-grounding-checker — RAG Answer Grounding & Citation Checker (Catch Hallucinated Claims)

**Check whether a RAG chatbot's answer is actually supported by its sources: per-claim support, invented-number detection, citation coverage, and a 0–100 grounding score — no judge model, no API keys.**

RAG answers fail quietly: the reply reads beautifully, cites a source, and still invents a price, a Sunday opening, or a policy that was never in the documents. `rag-grounding-checker` splits the answer into claims and checks each one against the source it cites — content-word overlap plus a hard rule that every number in a claim must exist in the supporting source.

## Features

- **Per-claim verdicts** — every sentence marked supported or not, with its word-overlap score and citations
- **Invented-number detection** — prices, dates, durations and quantities in the answer that appear nowhere in the cited source are named explicitly
- **Citation coverage** — share of factual claims carrying a valid `[S1]`-style citation; unknown citation IDs are flagged, not trusted
- **Abstention rewarded** — "I don't know, that is not in the documents" scores as grounded, because abstaining beats inventing
- **Grounding score 0–100 + verdict** — `GROUNDED` / `REVIEW` / `UNSUPPORTED`, with reasons in plain language
- **Transparent, not a judge model** — deterministic rules you can read and tune; no LLM call, no embeddings, nothing leaves your machine
- **CI-friendly exit codes** — 0 grounded, 1 review, 2 unsupported
- **Zero dependencies** — Python 3.9+ standard library only

## Quickstart

```bash
git clone https://github.com/armanahmed3/rag-grounding-checker
cd rag-grounding-checker

# Check the bundled fictional clinic FAQ answer (one claim is invented)
python3 rag_grounding_checker.py fixtures/clinic-faq.json

# A fully grounded answer
python3 rag_grounding_checker.py fixtures/grounded-answer.json

# Run the tests (10 tests)
python3 -m unittest -v
```

Live demo (runs in your browser, nothing uploaded): https://huggingface.co/spaces/flexfitfury9/rag-grounding-checker

## Example output

```markdown
## Grounding verdict: REVIEW (score 75/100)

- Citation coverage: 100.0%

### Why
- 1 of 3 claim(s) not supported by sources

### Claims
- [OK ] Teeth cleaning costs Rs 3,000 and takes 45 minutes . (overlap 1.0, citations ['S1'])
- [OK ] The clinic is open Monday to Saturday . (overlap 1.0, citations ['S2'])
- [BAD] We also offer free home visits every Sunday . (overlap 0.0, citations ['S2'])
```

The invented claim even carries a citation. Citations are not proof — checking them is.

## Input format

```json
{
  "answer": "Teeth cleaning costs Rs 3,000 [S1]. Open Monday to Saturday [S2].",
  "sources": [
    {"id": "S1", "text": "Teeth cleaning costs Rs 3,000 and takes 45 minutes."},
    {"id": "S2", "text": "The clinic is open Monday to Saturday, 10am to 8pm."}
  ]
}
```

## Limitations (honest)

- Word overlap is a proxy for support, not understanding. A claim that paraphrases heavily can score low while being true, and a claim reusing source words with flipped meaning ("not open on Sunday" vs "open on Sunday") can score high. Use it as a fast tripwire in front of human or judge-model review, not as the only gate for medical/legal answers.
- Sentence splitting is simple; very long compound sentences count as one claim.
- Numbers are compared as written (3,000 = 3000); spelled-out numbers ("three thousand") are not matched yet.

## Roadmap

- Negation-aware overlap (flag flipped claims)
- Spelled-out number matching
- Optional judge-model second pass for claims in the grey zone
- Batch mode over an eval set with a faithfulness trend report

## GitHub topics to set

`rag` `retrieval-augmented-generation` `llm` `hallucination` `grounding` `citations` `ai-chatbot` `llm-evaluation` `python` `ai-engineering`

## Author

Built by **Arman Ahmed** (Karachi, Pakistan) — AI engineering: AI receptionists, chatbots, voice agents, MCP tooling and automation for clinics and service businesses. Open to remote AI roles and client projects: https://github.com/armanahmed3

## License

MIT — see [LICENSE](LICENSE).
