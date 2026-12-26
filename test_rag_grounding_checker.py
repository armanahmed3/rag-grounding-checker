import json
import os
import unittest

from rag_grounding_checker import check_grounding, split_claims, render_markdown

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = [
    {"id": "S1", "text": "Teeth cleaning costs Rs 3,000 and takes 45 minutes."},
    {"id": "S2", "text": "The clinic is open Monday to Saturday, 10am to 8pm."},
]


class TestGrounding(unittest.TestCase):
    def test_fully_grounded_answer(self):
        r = check_grounding(
            "Teeth cleaning costs Rs 3,000 [S1]. The clinic is open Monday to "
            "Saturday [S2].", SOURCES)
        self.assertEqual(r.verdict, "GROUNDED")
        self.assertEqual(r.citation_coverage, 100.0)

    def test_invented_number_flagged(self):
        r = check_grounding("Teeth cleaning costs Rs 2,500 [S1].", SOURCES)
        self.assertNotEqual(r.verdict, "GROUNDED")
        self.assertIn("2500", r.claims[0].missing_numbers)

    def test_unsupported_claim_flagged(self):
        r = check_grounding("We offer free home visits every Sunday [S2].", SOURCES)
        self.assertTrue(r.unsupported_claims)

    def test_unknown_citation_flagged(self):
        r = check_grounding("Teeth cleaning costs Rs 3,000 [S9].", SOURCES)
        self.assertEqual(r.claims[0].unknown_citations, ["S9"])
        self.assertFalse(r.claims[0].supported)

    def test_abstention_is_grounded(self):
        r = check_grounding("I don't know — that is not in the documents.", SOURCES)
        self.assertEqual(r.verdict, "GROUNDED")
        self.assertEqual(r.score, 100)

    def test_uncited_supported_claim_lowers_coverage(self):
        r = check_grounding("Teeth cleaning costs Rs 3,000.", SOURCES)
        self.assertEqual(r.citation_coverage, 0.0)
        self.assertLess(r.score, 100)

    def test_empty_answer_reviews(self):
        self.assertEqual(check_grounding("", SOURCES).verdict, "REVIEW")

    def test_split_claims(self):
        self.assertEqual(len(split_claims("One claim. Second claim! Third?")), 3)

    def test_bad_source_shape_rejected(self):
        with self.assertRaises(ValueError):
            check_grounding("Hello.", [{"id": "S1"}])

    def test_bundled_fixture(self):
        with open(os.path.join(HERE, "fixtures", "clinic-faq.json")) as fh:
            data = json.load(fh)
        r = check_grounding(data["answer"], data["sources"])
        self.assertIn(r.verdict, ("REVIEW", "UNSUPPORTED"))
        self.assertTrue(r.unsupported_claims)
        self.assertIn("Grounding verdict", render_markdown(r))


if __name__ == "__main__":
    unittest.main()
