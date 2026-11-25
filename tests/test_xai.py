"""Unit tests for src/xai.py (sentence-level ablation explanations).

Uses tests/_ml_stubs.py to avoid requiring the real sentence-transformers /
numpy packages, and a small marker-word "model" so similarity moves in a
predictable direction without hardcoding every ablated-text combination.
"""

import unittest

from tests import _ml_stubs

_ml_stubs.install()

from src.xai import cosine_similarity, explain_match  # noqa: E402


class _MarkerModel:
    """Encodes text as a 1/0 vector over a fixed list of marker words, so
    cosine similarity reflects word overlap without needing a real model."""

    def __init__(self, markers):
        self.markers = markers

    def encode(self, texts, normalize_embeddings=True):
        return [self._vectorize(t) for t in texts]

    def _vectorize(self, text):
        low = text.lower()
        return [1.0 if marker in low else 0.0 for marker in self.markers]


class CosineSimilarityTests(unittest.TestCase):
    def test_identical_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)

    def test_orthogonal_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)

    def test_opposite_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0)


class ExplainMatchTests(unittest.TestCase):
    def setUp(self):
        self.model = _MarkerModel(["education", "transport", "migrants"])
        self.fund_text = "This fund supports education programs."

    def test_identifies_the_sentence_that_drives_the_match(self):
        plan_text = (
            "We invest in education heavily. "
            "We also build new transport links. "
            "Programs assist migrants directly."
        )

        result = explain_match(plan_text, self.fund_text, "Fund A", self.model)

        self.assertEqual(len(result["top_sentences"]), 3)
        top = result["top_sentences"][0]
        self.assertIn("education", top["sentence"].lower())
        self.assertGreater(top["importance"], 0)
        self.assertEqual(top["direction"], "↑ supports match")

    def test_irrelevant_sentence_hurts_the_match(self):
        plan_text = (
            "We invest in education heavily. "
            "We also build new transport links. "
            "Programs assist migrants directly."
        )

        result = explain_match(plan_text, self.fund_text, "Fund A", self.model)

        transport_entry = next(
            s for s in result["top_sentences"] if "transport" in s["sentence"].lower()
        )
        self.assertLess(transport_entry["importance"], 0)
        self.assertEqual(transport_entry["direction"], "↓ hurts match")

    def test_plan_text_too_short_returns_error(self):
        result = explain_match("Short.", self.fund_text, "Fund A", self.model)
        self.assertIn("error", result)

    def test_single_sentence_plan_yields_no_ablatable_sentences(self):
        # Regression context: ablating the only sentence in a plan leaves an
        # empty string, which is skipped, so top_sentences ends up empty.
        # This is exactly the shape blockchain.certify_matches needs to
        # tolerate (see tests/test_blockchain.py).
        plan_text = "This is a single long sentence about education policy."

        result = explain_match(plan_text, self.fund_text, "Fund A", self.model)

        self.assertEqual(result["top_sentences"], [])
        self.assertIn("overall semantic alignment", result["plain_summary"])


if __name__ == "__main__":
    unittest.main()
