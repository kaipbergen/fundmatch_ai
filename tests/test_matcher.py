"""Unit tests for src/matcher.py.

The heavy ML dependencies (faiss, sentence-transformers, langchain-core) are
stubbed out where unavailable — see tests/_ml_stubs.py — so these tests
exercise the real matching/explanation logic without needing the actual
models.
"""

import unittest

from tests import _ml_stubs

_ml_stubs.install()

from src.matcher import FundMatcher, generate_explanation  # noqa: E402


class _FakeArray(list):
    def astype(self, dtype):
        return self


class _FakeModel:
    def encode(self, texts, normalize_embeddings=True):
        return _FakeArray([[0.0]] * len(texts))


class _FakeIndex:
    """Mimics a FAISS flat index: when top_k exceeds ntotal, real FAISS pads
    the result with score=-1 and index=-1 for the missing slots."""

    def __init__(self, ntotal, force_invalid_at=None):
        self.ntotal = ntotal
        self._force_invalid_at = force_invalid_at

    def search(self, query, k):
        n_valid = min(k, self.ntotal)
        scores = [0.9 - 0.1 * i for i in range(n_valid)] + [-1.0] * (k - n_valid)
        indices = list(range(n_valid)) + [-1] * (k - n_valid)
        if self._force_invalid_at is not None:
            indices[self._force_invalid_at] = -1
        return [scores], [indices]


def _make_matcher(n_funds, force_invalid_at=None):
    matcher = FundMatcher.__new__(FundMatcher)
    matcher.model = _FakeModel()
    matcher.index = _FakeIndex(n_funds, force_invalid_at=force_invalid_at)
    matcher.metadata = [
        {"name": f"Fund {i}", "text": f"description of fund {i}"}
        for i in range(n_funds)
    ]
    return matcher


class MatchTopKTests(unittest.TestCase):
    def test_rejects_non_positive_top_k(self):
        matcher = _make_matcher(3)
        with self.assertRaises(ValueError):
            matcher.match("some plan text", top_k=0)
        with self.assertRaises(ValueError):
            matcher.match("some plan text", top_k=-1)

    def test_clamps_top_k_to_number_of_indexed_funds(self):
        # Regression test: requesting more matches than there are indexed
        # funds used to pass top_k straight to FAISS, which pads missing
        # slots with index -1. Python then silently indexed metadata[-1],
        # returning the *last* fund again instead of skipping the gap.
        matcher = _make_matcher(3)
        results = matcher.match("some plan text", top_k=10)
        self.assertEqual(len(results), 3)
        self.assertEqual(
            [r["fund_name"] for r in results],
            ["Fund 0", "Fund 1", "Fund 2"],
        )

    def test_skips_invalid_faiss_indices(self):
        matcher = _make_matcher(3, force_invalid_at=1)
        results = matcher.match("some plan text", top_k=3)
        self.assertEqual([r["fund_name"] for r in results], ["Fund 0", "Fund 2"])

    def test_empty_index_returns_no_results(self):
        matcher = _make_matcher(0)
        self.assertEqual(matcher.match("some plan text", top_k=3), [])


class GenerateExplanationTests(unittest.TestCase):
    def test_includes_shared_keywords(self):
        explanation = generate_explanation(
            plan_text="Our municipality invests heavily in vocational training programs.",
            fund_name="Erasmus+",
            fund_description="Supports vocational training and youth programs.",
            score=0.842,
        )
        self.assertIn("vocational", explanation)
        self.assertIn("84%", explanation)
        self.assertIn("Erasmus+", explanation)

    def test_falls_back_to_policy_alignment_without_overlap(self):
        explanation = generate_explanation(
            plan_text="Short text.",
            fund_name="Fund X",
            fund_description="Completely unrelated wording here.",
            score=0.5,
        )
        self.assertIn("policy alignment", explanation)


if __name__ == "__main__":
    unittest.main()
