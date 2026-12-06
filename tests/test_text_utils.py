"""Unit tests for src/text_utils.py. Pure stdlib, no third-party deps."""

import unittest

from src.text_utils import normalize_whitespace


class NormalizeWhitespaceTests(unittest.TestCase):
    def test_collapses_indented_triple_quoted_string_layout(self):
        # Mirrors how EU_FUNDS descriptions are written in
        # src/1_build_index.py: a triple-quoted string indented to match
        # the surrounding dict literal.
        text = """Horizon Europe is the EU's key funding programme.
        The Digital, Industry and Space cluster supports research in AI.
        Eligible activities include R&D projects."""

        result = normalize_whitespace(text)

        self.assertNotIn("\n", result)
        self.assertNotIn("  ", result)
        self.assertEqual(
            result,
            "Horizon Europe is the EU's key funding programme. "
            "The Digital, Industry and Space cluster supports research in AI. "
            "Eligible activities include R&D projects.",
        )

    def test_strips_leading_and_trailing_whitespace(self):
        self.assertEqual(normalize_whitespace("   padded   "), "padded")

    def test_leaves_already_clean_text_untouched(self):
        self.assertEqual(normalize_whitespace("one space between words"),
                         "one space between words")

    def test_does_not_glue_words_together(self):
        self.assertEqual(normalize_whitespace("word1\nword2"), "word1 word2")

    def test_empty_string_stays_empty(self):
        self.assertEqual(normalize_whitespace(""), "")

    def test_whitespace_only_string_becomes_empty(self):
        self.assertEqual(normalize_whitespace("   \n\t  "), "")


if __name__ == "__main__":
    unittest.main()
