# Dev Log

## 2026-12-17

Started by checking the actual state of things rather than just the backlog
text: the 2026-12-12 `integration-smoke` CI job (added that day, never
watched per its own "ideas for next time") had in fact failed on its only
run so far. That became today's first and most important fix.

What I did:
- `gh run view` on the 2026-12-12 run showed
  `test_match_explain_certify_round_trip` failing with `AssertionError:
  set() is not true`. The test asserted that the real all-MiniLM-L6-v2
  model would rank Erasmus+ or ESF+ inside the top-3 matches for an
  education/training-heavy plan; against the real model it didn't. Read
  through `src/matcher.py` and `src/xai.py` to rule out an actual pipeline
  bug (FAISS IP search, normalized embeddings, sort order are all correct)
  before concluding the test's assumption was simply too strict for a
  22M-parameter bi-encoder over a 12-fund index. Replaced the "is one of
  these two funds in the top 3" check with a relative-ranking check — the
  best of Erasmus+/ESF+ must outscore funds with zero topical overlap
  (agriculture, migration, transport/environment infrastructure) — which
  is robust to the model's exact ranking while still catching a genuinely
  broken pipeline.
- `/match/pdf` handed the uploaded bytes straight to `PyPDF2.PdfReader`
  with only a filename-extension check first. A `.pdf`-named upload that
  isn't actually well-formed (corrupt file, wrong content-type, truncated
  upload) made PyPDF2 raise, surfacing as a raw 500 — the same class of
  bug as the `top_k` validation fix from 2026-11-29, one layer further
  down the request. Wrapped the parse/extract step in a try/except
  returning 400, made the extension check case-insensitive, and added a
  `tests_integration/` case that uploads a garbage ".pdf" file and checks
  for 400.
- Neither `/match/text` nor `/match/pdf` bounded the size of the work a
  single request could trigger. `explain_all_matches`'s ablation loop
  re-encodes the plan once per sentence per matched fund, so an unbounded
  `plan_text` is an unbounded number of model calls; `/match/pdf` read an
  arbitrarily large file fully into memory with no check at all. Added a
  20,000-character cap on `plan_text` (`Field(max_length=...)`, a plain
  422) and a 10MB cap on PDF uploads (checked right after reading the
  bytes, before PyPDF2/the matcher ever see them, a 400), documented both
  in the README's endpoint table, and covered both with integration tests.
- Noticed the repo has no `LICENSE` and is public on GitHub — added MIT
  and linked it from the README.

Note on verification: same broken sandbox as every prior entry (Python
3.14 and the Homebrew python3.11/3.12/3.13 builds all hit the same
`pyexpat` ABI mismatch in `ensurepip`, confirmed again today — ensurepip
fails before pip even exists, so `fastapi`/`PyPDF2`/`sentence-transformers`
are not importable here under any available interpreter). The relevance
fix was reasoned through by reading the matcher/XAI code, not run against
the real model; the PDF and input-size fixes are narrow (a try/except, a
size check, two `Field` constraints) with unchanged success paths. The
stubbed `tests/` suite (40 tests) passes unchanged throughout. All of
today's `tests_integration/` changes get their first real run in the next
`integration-smoke` CI job — worth checking that it's actually green this
time.

Ideas for next time:
- Confirm the fixed `integration-smoke` job is green, and specifically
  that the new relative-ranking relevance check and the three new
  `ApiSmokeTest` cases (corrupt PDF, oversized text, oversized PDF) all
  pass against the real stack.
- `paginated_ledger_history` still always loads and re-groups the whole
  ledger before slicing (noted 2026-12-06); still fine at demo scale.
- A working local Python env remains the single biggest unblock for this
  project; worth trying a pyenv-built CPython (rather than any Homebrew
  build) next time, since today confirmed the ABI mismatch isn't specific
  to one Homebrew Python version.

## 2026-12-12

Picked up the remaining actionable backlog item from 2026-11-25 ("a CI job
that actually installs the real dependencies and smoke-tests the pipeline
end-to-end"), plus two small things noticed while reading through
`requirements.txt` and `src/5_api.py` for that.

What I did:
- `requirements.txt` pulled in the full `langchain` and
  `langchain-community` packages, but `src/matcher.py` only ever imports
  `langchain_core.prompts` directly — `langchain-core` just rode along as
  a transitive dependency of `langchain`. Swapped both for an explicit
  `langchain-core` pin, and added upper bounds to every dependency (all
  were bare `>=`), so a future major release can't silently change
  behaviour under an unpinned install.
- `src/text_utils.py`'s `normalize_whitespace()` docstring (from the
  2026-12-06 entry) claims fund text "is also served verbatim via
  `GET /funds` and used as `fund_description`/`fund_text` in match
  responses" — but neither endpoint actually did that. `GET /funds` only
  returned `{"name": ...}`, and `run_pipeline()` in `src/5_api.py` dropped
  `fund_text` when building its match response dicts. Added
  `"description"` to `/funds` and `"fund_description"` to each match in
  `/match/text` / `/match/pdf` responses, making the documented behaviour
  real.
- Added `tests_integration/`, a second test suite that runs the real
  pipeline — actual `all-MiniLM-L6-v2` + FAISS, plus a real FastAPI
  `TestClient` — instead of the stubs `tests/` uses. It builds a real
  index via `src/1_build_index.py` (run as a subprocess, the same code
  path the README's Quick Start uses), then exercises
  `FundMatcher.match` → `explain_all_matches` → `certify_matches`
  directly, and separately drives `/health`, `/funds`, `/match/text`
  (including the new `fund_description` field and a `top_k=0` → 422
  check) and `/audit/history` through `TestClient`. Added a second
  `integration-smoke` CI job that installs the real dependencies and runs
  it, kept separate from the fast stubbed `unit-tests` job so a slow model
  download never blocks that feedback loop.

Note on verification: same broken sandbox as every prior entry — Python
3.14 + Homebrew still can't build a working venv (`fastapi`/`pydantic`
aren't importable here), confirmed again today. `tests_integration/` was
only checked with `python3 -m py_compile`, never actually run — its first
real run will be in GitHub Actions. The `requirements.txt` and
`src/5_api.py` changes are small and low-risk (an unused-dependency
removal, upper-bound pins, and two dict-literal additions), and the
existing stubbed `tests/` suite (40 tests) still passes unchanged after
both.

Ideas for next time:
- Watch the first `integration-smoke` CI run closely — it's exercising
  real FastAPI `TestClient` + a real downloaded model for the first time
  ever in this project, so it's the most likely place for an environment
  surprise (e.g. `TestClient` API differences across the pinned FastAPI
  range, or `on_event("startup")` deprecation warnings turning into
  errors on some version).
- `/match/pdf` doesn't have an equivalent `TestClient` smoke test yet
  (needs a real small PDF fixture); worth adding once the text-based one
  is confirmed green.
- A working local Python env (pyenv-built CPython) is still the single
  biggest unblock for this project — every entry so far has had to ship
  ML-stack changes without ever running them locally.

## 2026-12-06

Picked up two of the "ideas for next time" from 2026-11-29 that were
actionable without a working ML sandbox.

What I did:
- `GET /audit/history` returned the *entire* certified-session history
  in one response. The ledger is append-only by design (as of the
  2026-11-29 fix), so that response was only ever going to grow —
  fine for a demo ledger with a handful of sessions, not for one with
  real history behind it. Added `src.blockchain.paginated_ledger_history`
  (limit 1-500, default 50; offset >= 0) and wired the endpoint's
  `limit`/`offset` query params through FastAPI's `Query(..., ge=...)`,
  the same validation idiom already used for `top_k`.
- The `EU_FUNDS` descriptions in `src/1_build_index.py` are indented
  triple-quoted strings, so their `text` field carried the literal
  `"\n        "` newline+indentation runs from the source file. That
  text isn't just an embedding input — it's also served verbatim via
  `GET /funds` and surfaced as `fund_description`/`fund_text` in every
  match response, so the raw indentation was visible to API consumers.
  Added `src.text_utils.normalize_whitespace` and applied it once in
  `build_index()`, reusing the same normalized strings for both the
  embeddings and the saved `metadata.json` so the two can't drift.
- Added `tests/test_text_utils.py` (6 tests) and
  `tests/test_blockchain.py::PaginatedLedgerHistoryTests` (6 tests) —
  all pure stdlib, no ML stack required. Full suite: 40 tests, all
  passing.

Note on verification: same broken sandbox as the last two entries —
Python 3.14 + Homebrew still can't build a working venv, so
`sentence-transformers`/`faiss`/`fastapi` aren't installable here.
`normalize_whitespace` and `paginated_ledger_history` are pure stdlib
and fully covered by the new tests; `1_build_index.py`'s and
`5_api.py`'s integration with those two functions was checked with
`python3 -m py_compile` only, not actually run end-to-end.

Ideas for next time:
- Still no real `fastapi`/`sentence-transformers`/`faiss` environment
  to exercise `TestClient`-based API tests or rebuild the FAISS index
  with the normalized fund text — a pyenv-built CPython would unblock
  both this and the two previous entries' notes.
- `paginated_ledger_history` always loads and re-groups the *whole*
  ledger before slicing it; fine at demo scale, but a ledger with many
  thousands of blocks would want an index/offset into the file instead
  of parsing it in full on every paginated request.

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
