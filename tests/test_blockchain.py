"""Unit tests for the SHA-256 chained ledger in src/blockchain.py.

Pure stdlib: no third-party dependencies are needed to run these.
"""

import json
import os
import tempfile
import unittest

from src.blockchain import (
    GENESIS_HASH,
    certify_matches,
    create_block,
    sha256_hash,
    verify_chain,
)


class Sha256HashTests(unittest.TestCase):
    def test_deterministic_regardless_of_key_order(self):
        self.assertEqual(
            sha256_hash({"a": 1, "b": 2}),
            sha256_hash({"b": 2, "a": 1}),
        )

    def test_changes_when_payload_changes(self):
        self.assertNotEqual(sha256_hash({"a": 1}), sha256_hash({"a": 2}))


class CreateBlockTests(unittest.TestCase):
    def test_links_to_previous_hash_and_self_hashes_header(self):
        block = create_block(0, "TEST", {"x": 1}, GENESIS_HASH)
        self.assertEqual(block["header"]["previous_hash"], GENESIS_HASH)
        self.assertEqual(block["header"]["payload_hash"], sha256_hash({"x": 1}))
        self.assertEqual(block["block_hash"], sha256_hash(block["header"]))


class VerifyChainTests(unittest.TestCase):
    def _build_chain(self):
        b0 = create_block(0, "A", {"n": 1}, GENESIS_HASH)
        b1 = create_block(1, "B", {"n": 2}, b0["block_hash"])
        return [b0, b1]

    def test_valid_chain_passes(self):
        self.assertTrue(verify_chain(self._build_chain()))

    def test_detects_tampered_header(self):
        chain = self._build_chain()
        chain[0]["header"]["record_type"] = "TAMPERED"
        self.assertFalse(verify_chain(chain))

    def test_detects_tampered_payload_without_touching_header(self):
        # Regression test: verify_chain previously only checked that the
        # header hashed to block_hash and that previous_hash linked up, but
        # never re-hashed the payload and compared it to the header's
        # payload_hash. That meant a block's payload could be edited after
        # the fact and the chain would still report itself as valid.
        chain = self._build_chain()
        chain[0]["payload"]["n"] = 999
        self.assertFalse(verify_chain(chain))

    def test_detects_broken_previous_hash_link(self):
        chain = self._build_chain()
        chain[1]["header"]["previous_hash"] = "deadbeef" * 8
        self.assertFalse(verify_chain(chain))

    def test_empty_chain_is_valid(self):
        self.assertTrue(verify_chain([]))


class CertifyMatchesTests(unittest.TestCase):
    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.makedirs(os.path.join(self._tmp.name, "data"), exist_ok=True)
        os.chdir(self._tmp.name)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def test_builds_one_block_per_document_plus_one_per_match(self):
        matches = [
            {"fund_name": "Fund A", "similarity_score": 0.9, "rank": 1},
            {"fund_name": "Fund B", "similarity_score": 0.8, "rank": 2},
        ]
        xai = [
            {"plain_summary": "summary A", "top_sentences": [{"sentence": "s1"}]},
            {"plain_summary": "summary B", "top_sentences": [{"sentence": "s2"}]},
        ]

        result = certify_matches("plan.txt", "Our plan text.", matches, xai)

        self.assertEqual(result["total_blocks"], 3)  # 1 document + 2 matches
        self.assertTrue(result["chain_valid"])
        self.assertTrue(os.path.exists("data/blockchain_ledger.json"))

        with open("data/blockchain_ledger.json", encoding="utf-8") as f:
            saved = json.load(f)
        self.assertEqual(saved["final_hash"], result["final_hash"])

    def test_tolerates_xai_with_no_top_sentences(self):
        # Regression test for the empty-top_sentences edge case that can
        # happen for very short / single-sentence municipal plans (see
        # src/xai.py's sentence ablation loop).
        matches = [{"fund_name": "Fund A", "similarity_score": 0.5, "rank": 1}]
        xai = [{"plain_summary": "no strong driver", "top_sentences": []}]

        result = certify_matches("short_plan.txt", "Too short.", matches, xai)

        self.assertEqual(result["total_blocks"], 2)
        self.assertTrue(result["chain_valid"])


if __name__ == "__main__":
    unittest.main()
