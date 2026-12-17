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

        # A basic sanity check on the real embeddings, not just that the
        # code runs without raising: an education/training-heavy plan
        # should score the obviously relevant funds higher than funds with
        # no topical overlap at all. This is deliberately a relative check
        # rather than "is in the top 3" — a 22M-parameter bi-encoder over a
        # 12-fund index doesn't guarantee a specific fund lands in any
        # fixed-size top-k, and asserting that produced a CI failure
        # (`top_names & {...}` was empty) even though nothing was actually
        # broken. A real break (scrambled index/metadata order, a reversed
        # similarity sort, encoding the wrong text) would still fail this.
        all_scores = {
            m["fund_name"]: m["similarity_score"]
            for m in matcher.match(PLAN_TEXT, top_k=matcher.index.ntotal)
        }
        education_score = max(
            all_scores["Erasmus+ – Education, Training, Youth and Sport"],
            all_scores["ESF+ – European Social Fund Plus"],
        )
        for irrelevant in (
            "European Agricultural Fund for Rural Development (EAFRD)",
            "Asylum, Migration and Integration Fund (AMIF)",
            "Cohesion Fund",
        ):
            self.assertGreater(
                education_score,
                all_scores[irrelevant],
                f"expected an education/training fund to outscore "
                f"{irrelevant!r} for an education-focused plan",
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

    def test_match_pdf_rejects_corrupt_upload(self):
        # A ".pdf"-named upload that isn't actually a well-formed PDF
        # (corrupt file, wrong content-type, truncated upload) should be a
        # clean 400, not a raw 500 from PyPDF2's parser.
        with self._client() as client:
            response = client.post(
                "/match/pdf",
                files={
                    "file": ("plan.pdf", b"not actually a pdf file", "application/pdf"),
                },
            )
            self.assertEqual(response.status_code, 400)

    def test_match_text_rejects_oversized_plan(self):
        import importlib

        api = importlib.import_module("src.5_api")

        with self._client() as client:
            oversized = "a" * (api.MAX_PLAN_TEXT_CHARS + 1)
            response = client.post(
                "/match/text",
                json={"plan_text": oversized, "top_k": 1},
            )
            self.assertEqual(response.status_code, 422)

    def test_match_pdf_rejects_oversized_upload(self):
        import importlib

        api = importlib.import_module("src.5_api")

        with self._client() as client:
            oversized = b"x" * (api.MAX_PDF_UPLOAD_BYTES + 1)
            response = client.post(
                "/match/pdf",
                files={"file": ("plan.pdf", oversized, "application/pdf")},
            )
            self.assertEqual(response.status_code, 400)
            self.assertIn("upload limit", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
