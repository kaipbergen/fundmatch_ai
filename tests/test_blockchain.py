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
    ledger_history,
    paginated_ledger_history,
    sha256_hash,
    verify_chain,
)
from src.blockchain import _load_existing_ledger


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


class AppendOnlyLedgerTests(unittest.TestCase):
    """certify_matches() should extend the existing ledger across sessions
    rather than overwriting it with a fresh single-session chain each time
    — otherwise the "tamper-proof audit trail" is only ever one request
    deep, and every previous certification is silently discarded."""

    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.makedirs(os.path.join(self._tmp.name, "data"), exist_ok=True)
        os.chdir(self._tmp.name)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def _matches_and_xai(self, fund_name="Fund A"):
        matches = [{"fund_name": fund_name, "similarity_score": 0.9, "rank": 1}]
        xai = [{"plain_summary": "summary", "top_sentences": [{"sentence": "s"}]}]
        return matches, xai

    def test_second_session_appends_onto_first_instead_of_replacing_it(self):
        matches, xai = self._matches_and_xai("Fund A")
        first = certify_matches("plan1.txt", "First plan.", matches, xai)
        self.assertEqual(first["total_blocks"], 2)
        self.assertEqual(first["new_blocks"], 2)

        matches2, xai2 = self._matches_and_xai("Fund B")
        second = certify_matches("plan2.txt", "Second plan.", matches2, xai2)

        self.assertEqual(second["new_blocks"], 2)
        self.assertEqual(second["total_blocks"], 4)
        self.assertTrue(second["chain_valid"])
        # The first session's blocks are still there, untouched.
        self.assertEqual(second["ledger"][0]["header"]["previous_hash"], GENESIS_HASH)
        self.assertEqual(second["ledger"][1]["payload"]["fund_name"], "Fund A")
        self.assertEqual(second["ledger"][3]["payload"]["fund_name"], "Fund B")
        # Second session's first block links to the first session's last block.
        self.assertEqual(
            second["ledger"][2]["header"]["previous_hash"],
            first["final_hash"],
        )

    def test_whole_chain_still_fails_if_an_earlier_session_was_tampered(self):
        matches, xai = self._matches_and_xai("Fund A")
        certify_matches("plan1.txt", "First plan.", matches, xai)

        with open("data/blockchain_ledger.json", encoding="utf-8") as f:
            saved = json.load(f)
        saved["ledger"][0]["payload"]["filename"] = "tampered.txt"
        with open("data/blockchain_ledger.json", "w", encoding="utf-8") as f:
            json.dump(saved, f)

        matches2, xai2 = self._matches_and_xai("Fund B")
        second = certify_matches("plan2.txt", "Second plan.", matches2, xai2)
        self.assertFalse(second["chain_valid"])

    def test_missing_or_corrupt_ledger_file_starts_a_fresh_chain(self):
        self.assertEqual(_load_existing_ledger("data/no_such_file.json"), [])

        with open("data/blockchain_ledger.json", "w", encoding="utf-8") as f:
            f.write("not valid json")
        self.assertEqual(_load_existing_ledger("data/blockchain_ledger.json"), [])

        matches, xai = self._matches_and_xai()
        result = certify_matches("plan.txt", "Some plan.", matches, xai)
        self.assertEqual(result["total_blocks"], 2)
        self.assertTrue(result["chain_valid"])


class LedgerHistoryTests(unittest.TestCase):
    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.makedirs(os.path.join(self._tmp.name, "data"), exist_ok=True)
        os.chdir(self._tmp.name)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def test_empty_when_no_ledger_persisted_yet(self):
        self.assertEqual(ledger_history(), [])

    def test_groups_blocks_into_one_entry_per_certified_session(self):
        matches1 = [
            {"fund_name": "Fund A", "similarity_score": 0.9, "rank": 1},
            {"fund_name": "Fund B", "similarity_score": 0.7, "rank": 2},
        ]
        xai1 = [
            {"plain_summary": "s", "top_sentences": []},
            {"plain_summary": "s", "top_sentences": []},
        ]
        certify_matches("plan1.txt", "First plan.", matches1, xai1)

        matches2 = [{"fund_name": "Fund C", "similarity_score": 0.8, "rank": 1}]
        xai2 = [{"plain_summary": "s", "top_sentences": []}]
        certify_matches("plan2.txt", "Second plan.", matches2, xai2)

        history = ledger_history()

        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["filename"], "plan1.txt")
        self.assertEqual(
            [m["fund_name"] for m in history[0]["matches"]],
            ["Fund A", "Fund B"],
        )
        self.assertEqual(history[1]["filename"], "plan2.txt")
        self.assertEqual(
            [m["fund_name"] for m in history[1]["matches"]],
            ["Fund C"],
        )


class PaginatedLedgerHistoryTests(unittest.TestCase):
    def setUp(self):
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.makedirs(os.path.join(self._tmp.name, "data"), exist_ok=True)
        os.chdir(self._tmp.name)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def _certify_sessions(self, count):
        for i in range(count):
            matches = [{"fund_name": f"Fund {i}", "similarity_score": 0.5, "rank": 1}]
            xai = [{"plain_summary": "s", "top_sentences": []}]
            certify_matches(f"plan{i}.txt", f"Plan number {i}.", matches, xai)

    def test_empty_ledger_reports_zero_total(self):
        page = paginated_ledger_history()
        self.assertEqual(page, {"total": 0, "limit": 50, "offset": 0, "sessions": []})

    def test_default_page_returns_everything_for_a_small_ledger(self):
        self._certify_sessions(3)
        page = paginated_ledger_history()
        self.assertEqual(page["total"], 3)
        self.assertEqual([s["filename"] for s in page["sessions"]],
                         ["plan0.txt", "plan1.txt", "plan2.txt"])

    def test_limit_and_offset_slice_the_chronological_history(self):
        self._certify_sessions(5)
        page = paginated_ledger_history(limit=2, offset=1)
        self.assertEqual(page["total"], 5)
        self.assertEqual(page["limit"], 2)
        self.assertEqual(page["offset"], 1)
        self.assertEqual([s["filename"] for s in page["sessions"]],
                         ["plan1.txt", "plan2.txt"])

    def test_offset_past_the_end_returns_no_sessions_but_keeps_total(self):
        self._certify_sessions(2)
        page = paginated_ledger_history(limit=10, offset=50)
        self.assertEqual(page["total"], 2)
        self.assertEqual(page["sessions"], [])

    def test_rejects_non_positive_limit(self):
        with self.assertRaises(ValueError):
            paginated_ledger_history(limit=0)

    def test_rejects_negative_offset(self):
        with self.assertRaises(ValueError):
            paginated_ledger_history(offset=-1)


if __name__ == "__main__":
    unittest.main()
