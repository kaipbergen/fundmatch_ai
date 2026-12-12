"""End-to-end smoke test against the *real* ML stack (sentence-transformers,
faiss, langchain-core) and the real FastAPI app — as opposed to tests/, which
stubs those dependencies out (see tests/_ml_stubs.py) so it can run on plain
stdlib Python.

This suite needs the actual dependencies installed:

    pip install -r requirements.txt httpx
    python -m unittest discover -s tests_integration -v

It is intentionally kept separate from tests/ (its own top-level directory,
its own CI job) so that:
  - the fast stubbed unit suite keeps running with no install step and no
    model download, exactly as it does today;
  - this slower suite, which downloads the real all-MiniLM-L6-v2 model and
    exercises the FastAPI layer with a real TestClient, can be skipped or
    retried independently if it's ever flaky due to network/model download.

It builds a real FAISS index from the actual EU_FUNDS data (via
src/1_build_index.py, run as a subprocess so it uses the exact code path a
user running the Quick Start README commands would use) and then exercises
FundMatcher -> explain_all_matches -> certify_matches, plus the FastAPI
endpoints in src/5_api.py, against that real index.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PLAN_TEXT = (
    "The Municipality of Florence presents its 2024-2030 Strategic "
    "Development Plan. Our city prioritizes education excellence, "
    "university partnerships, and vocational training programs. We aim "
    "to support young people entering the workforce and improve digital "
    "skills across all age groups."
)


class _RealPipelineTestCase(unittest.TestCase):
    """Shared setup: build a real FAISS index once in a scratch directory,
    then run every test from inside that directory so none of this writes
    into the repo's own data/ or outputs/ directories."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmpdir = cls._tmp.name

        build_script = os.path.join(REPO_ROOT, "src", "1_build_index.py")
        subprocess.run(
            [sys.executable, build_script],
            cwd=cls.tmpdir,
            check=True,
            timeout=300,
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self._cwd = os.getcwd()
        os.chdir(self.tmpdir)

    def tearDown(self):
        os.chdir(self._cwd)


class FullPipelineSmokeTest(_RealPipelineTestCase):
    def test_match_explain_certify_round_trip(self):
        from src.blockchain import certify_matches
        from src.matcher import FundMatcher
        from src.xai import explain_all_matches

        matcher = FundMatcher(
            index_dir=os.path.join(self.tmpdir, "data", "faiss_index")
        )
        matches = matcher.match(PLAN_TEXT, top_k=3)

        self.assertEqual(len(matches), 3)
        self.assertTrue(all(0.0 <= m["similarity_score"] <= 1.0 for m in matches))
        self.assertTrue(all(m["fund_text"] for m in matches))

        # An education/training-heavy plan should surface at least one of
        # the obviously relevant funds near the top, not just arbitrary
        # ones — a basic sanity check on the real embeddings, not just that
        # the code runs without raising.
        top_names = {m["fund_name"] for m in matches}
        self.assertTrue(
            top_names
            & {
                "Erasmus+ – Education, Training, Youth and Sport",
                "ESF+ – European Social Fund Plus",
            }
        )

        xai = explain_all_matches(PLAN_TEXT, matches)
        self.assertEqual(len(xai), len(matches))
        for explanation in xai:
            self.assertIn("plain_summary", explanation)
            self.assertIn("top_sentences", explanation)

        result = certify_matches("smoke_plan.txt", PLAN_TEXT, matches, xai)
        self.assertTrue(result["chain_valid"])
        self.assertEqual(result["total_blocks"], 1 + len(matches))


class ApiSmokeTest(_RealPipelineTestCase):
    """Exercises src/5_api.py through a real FastAPI TestClient instead of
    calling the pipeline functions directly. The stubbed tests/ suite can't
    reach this layer at all, so it's the only place a regression purely in
    the API glue (route wiring, Pydantic validation, response shaping)
    would get caught before a real deployment."""

    def _client(self):
        import importlib

        from fastapi.testclient import TestClient

        api = importlib.import_module("src.5_api")
        return TestClient(api.app)

    def test_health_funds_match_and_audit_endpoints(self):
        with self._client() as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertTrue(health.json()["model_loaded"])

            funds = client.get("/funds").json()["funds"]
            self.assertEqual(len(funds), 12)
            self.assertTrue(all("name" in f and "description" in f for f in funds))

            response = client.post(
                "/match/text",
                json={"plan_text": PLAN_TEXT, "top_k": 2},
            )
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(len(body["matches"]), 2)
            for match in body["matches"]:
                self.assertIn("fund_description", match)
                self.assertTrue(match["fund_description"])
            self.assertTrue(body["blockchain"]["chain_valid"])

            bad = client.post(
                "/match/text",
                json={"plan_text": PLAN_TEXT, "top_k": 0},
            )
            self.assertEqual(bad.status_code, 422)

            history = client.get("/audit/history").json()
            self.assertEqual(history["total"], 1)
            self.assertEqual(history["sessions"][0]["filename"], "plan.txt")


if __name__ == "__main__":
    unittest.main()
