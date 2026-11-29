# Dev Log

## 2026-11-29

Picked up the two "ideas for next time" from 2026-11-25 that were
actually actionable without the ML stack installed.

What I did:
- `certify_matches()` used to rebuild `data/blockchain_ledger.json`
  from genesis on every single request, overwriting whatever was
  there before. For a system whose whole pitch is a "tamper-proof
  audit trail", that meant the trail was never more than one request
  deep. It now loads the existing ledger and appends this session's
  blocks onto it, continuing the hash chain. A missing/corrupt ledger
  file starts fresh, but a ledger that's merely *tampered with* is
  still extended as-is, so the tamper keeps surfacing in
  `chain_valid` instead of being silently wiped by a rebuild.
- Added `src.blockchain.ledger_history()` and a `GET /audit/history`
  endpoint to actually make that ledger queryable, grouping the flat
  block list into one entry per certified matching session.
- Fixed a real bug in the API: `FundMatcher.match()` raises
  `ValueError` for `top_k < 1` (from the 2026-11-25 fix), but neither
  `/match/text` nor `/match/pdf` validated `top_k` first, so bad
  input surfaced as a bare 500 instead of a clean validation error.
  Both now use Pydantic/FastAPI's `Field(ge=1)` / `Query(ge=1)`.

Note on verification: same broken sandbox as last time — Python 3.14
+ Homebrew can't build a working venv, so `fastapi` still isn't
installable here. The ledger/history logic is pure stdlib and fully
covered by `tests/test_blockchain.py` (28 tests, all passing); the two
API-layer changes (`top_k` validation, `/audit/history`) are thin,
well-documented FastAPI idioms that compile cleanly but weren't
exercised with `TestClient`.

Ideas for next time:
- Get a working Python env (pyenv-built CPython rather than the
  Homebrew one) so the real `fastapi`/`sentence-transformers`/`faiss`
  stack — and `TestClient`-based API tests — can actually run.
- `/audit/history` has no pagination; fine for a demo ledger, not for
  one with thousands of sessions.
- The EU fund descriptions in `src/1_build_index.py` are triple-quoted
  strings with embedded indentation (literal `"\n        "` runs in
  the text). Harmless for embeddings, but worth normalizing with
  `" ".join(text.split())` if that text is ever surfaced to users.

## 2026-11-25

Found zero test coverage and no CI on first read-through, so today was
about correctness and regression safety rather than new features.

What I did:
- Removed ~300 lines of duplicated logic: `src/2_matcher.py`,
  `src/3_xai.py` and `src/4_blockchain.py` were full copies of
  `src/matcher.py` / `src/xai.py` / `src/blockchain.py` (kept separate
  only because a module starting with a digit can't be `import`ed
  normally). The two copies had already drifted — `4_blockchain.py` was
  missing a guard `blockchain.py` had picked up. Turned the numbered
  files into thin wrappers so there's one implementation to maintain.
- Fixed a real correctness bug in `src/blockchain.py`: `verify_chain()`
  never re-hashed a block's payload and compared it against the
  header's `payload_hash`, so editing a certified match's score/fund
  name/XAI summary in place went completely undetected — the opposite
  of what a "tamper-proof audit ledger" is for.
- Fixed a real bug in `src/matcher.py`: `FundMatcher.match()` passed
  `top_k` straight to FAISS without clamping it to the number of
  indexed funds. FAISS pads missing results with index `-1`, which
  Python then silently indexes as the *last* fund, producing a
  duplicate "ghost" match instead of a shorter result list.
- Added `tests/` (23 tests, all passing) covering the above plus
  `generate_explanation`'s keyword-overlap logic and the sentence-level
  XAI ablation ranking. The heavy ML dependencies are stubbed via
  `tests/_ml_stubs.py` only when the real packages aren't installed, so
  the suite runs on stdlib Python alone.
- Added a GitHub Actions workflow (`.github/workflows/tests.yml`) to
  run the suite on every push/PR, and documented testing in the README.

Note on verification: this sandbox's Python 3.14 + Homebrew install has
a broken pip/venv (a `platform.mac_ver()` / `truststore` issue plus a
`pyexpat` ABI mismatch), unrelated to this project, so the real ML
stack (`faiss`, `sentence-transformers`, `langchain`) could not be
installed or exercised locally. All new tests were written to run
without those packages and were verified to pass with `python3 -m
unittest discover -s tests`, and each regression test was confirmed to
fail against the pre-fix code before being confirmed to pass after.

Ideas for next time:
- `5_api.py`'s `/match/pdf` doesn't validate `top_k` from the query
  string the way `/match/text` now implicitly does via
  `FundMatcher.match`'s new check — worth confirming the HTTP error
  path returns a clean 4xx instead of a raw `ValueError` traceback.
- No persistence/history endpoint — every `/match/*` call re-certifies
  a fresh one-off blockchain ledger that overwrites
  `data/blockchain_ledger.json`. An append-only ledger (or one ledger
  file per request) would make the "audit trail" claim meaningfully
  queryable over time.
- Consider pinning `requirements.txt` to tested version ranges and
  adding a CI job that actually installs them and smoke-tests
  `FundMatcher`/`explain_all_matches`/`certify_matches` end-to-end
  against a tiny real model, to catch integration issues the stubbed
  unit tests can't.
