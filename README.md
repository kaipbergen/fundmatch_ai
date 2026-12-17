# 🇪🇺 FundMatch AI

A production-ready NLP system that semantically matches Italian municipal development plans to EU funding programmes using RAG, sentence embeddings, and sentence-level XAI explanations.

## 🎯 Project Highlights

Italian municipalities struggle to identify relevant EU funding — there are hundreds of programmes and matching requires deep domain knowledge. FundMatch AI automates this using semantic search, not keyword matching.

- **84%+ similarity accuracy** on real municipal plan documents
- **Sentence-level XAI** — explains exactly which sentences in the plan drove each match
- **SHA-256 blockchain audit** — tamper-proof certification of the full pipeline
- **Production REST API** — PDF upload support via FastAPI

## 🏗️ Architecture

```
Municipal Plan (PDF / plain text)
         ↓
Sentence Embeddings (sentence-transformers all-MiniLM-L6-v2)
         ↓
FAISS Vector Search → Top-3 EU Funding Programmes
         ↓
Sentence-level Ablation XAI
(mask each sentence, measure similarity drop → importance score)
         ↓
FastAPI Response + SHA-256 Blockchain Certification
```

## 🔧 Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Embeddings | sentence-transformers | Semantic document encoding |
| Vector search | FAISS (faiss-cpu) | Fast similarity search |
| RAG pipeline | LangChain | Document chunking + retrieval |
| XAI | Sentence-level ablation | Explainable recommendations |
| Backend | FastAPI + uvicorn | REST API with PDF upload |
| Audit | SHA-256 chained ledger | Tamper-proof certification |

## 📊 Example Response

```json
{
  "matches": [
    {
      "rank": 1,
      "fund_name": "Erasmus+ – Education, Training, Youth and Sport",
      "similarity_pct": "84.2%",
      "fund_description": "Erasmus+ is the EU programme for education, training, youth and sport. ...",
      "xai": {
        "plain_summary": "Match driven by shared focus on vocational training and social inclusion.",
        "top_sentences": [
          {"sentence": "We aim to strengthen vocational training programs", "importance": 0.042, "direction": "↑ supports match"},
          {"sentence": "social inclusion measures for migrants", "importance": 0.031, "direction": "↑ supports match"}
        ]
      }
    }
  ],
  "blockchain": {
    "total_blocks": 4,
    "new_blocks": 4,
    "chain_valid": true
  }
}
```

## 🎓 Key Implementation Details

### 1️⃣ Semantic Search vs Keyword Matching
Traditional keyword search fails for EU funding — "digital skills" and "ICT capacity building" mean the same thing. Sentence embeddings capture semantic meaning regardless of wording.

### 2️⃣ Sentence-level Ablation XAI
```python
# For each sentence in the plan:
# 1. Remove it from the document
# 2. Re-embed the reduced document
# 3. Measure similarity drop → importance score
importance = original_similarity - reduced_similarity
```

### 3️⃣ Blockchain Audit Trail
```python
# Each match is certified with SHA-256 chaining
block = {
    "index": i,
    "data": match_result,
    "previous_hash": chain[-1]["hash"],
    "hash": sha256(previous_hash + data)
}
```

The ledger (`data/blockchain_ledger.json`) is cumulative: each call to
`certify_matches()` appends its blocks onto whatever chain already exists
instead of overwriting it, so it's a genuine audit trail across matching
sessions, not a single-request snapshot. A response's `blockchain.total_blocks`
is the full ledger size; `blockchain.new_blocks` is how many blocks this
particular request added.

## 🇪🇺 EU Funds Indexed

Horizon Europe, ERDF, ESF+, Cohesion Fund, LIFE Programme, Erasmus+, JTF, CEF, EAFRD, AMIF, InvestEU, EU4Health

## 🚀 Quick Start

```bash
pip install -r requirements.txt

# Build FAISS index from EU fund descriptions
python src/1_build_index.py

# Start API
uvicorn src.5_api:app --reload

# Match a municipal plan
curl -X POST http://localhost:8000/match/text \
  -H "Content-Type: application/json" \
  -d '{"plan_text": "Our municipality focuses on education and digital skills...", "top_k": 3}'
```

## 📋 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/match/text` | Match from plain text (`plan_text` capped at 20,000 characters) |
| `POST` | `/match/pdf` | Match from PDF upload (capped at 10MB) |
| `GET` | `/funds` | List all indexed EU funds, with their descriptions |
| `GET` | `/audit/history?limit=&offset=` | Paginate certified matching sessions on the blockchain ledger (`limit` 1-500, default 50) |
| `GET` | `/health` | Health check |

## 🧪 Testing

```bash
python -m unittest discover -s tests -v
```

The suite covers the matching, XAI and blockchain logic in isolation and
runs on a plain Python standard library — it stubs out the heavy ML
dependencies (`faiss`, `sentence-transformers`, `langchain-core`) when
they aren't installed, so `pip install -r requirements.txt` is not
required just to run the tests. CI runs this suite on every push and
pull request (see `.github/workflows/tests.yml`).

A second suite, `tests_integration/`, runs the real pipeline end to end —
the actual `all-MiniLM-L6-v2` model, FAISS index, and a real FastAPI
`TestClient` hitting `/health`, `/funds`, `/match/text` and
`/audit/history` — to catch integration issues the stubbed unit tests
can't (route wiring, Pydantic validation, response shape). It needs the
real dependencies:

```bash
pip install -r requirements.txt httpx
python -m unittest discover -s tests_integration -v
```

CI runs it as a separate `integration-smoke` job so a slow model
download never blocks the fast unit-test feedback loop.

## 📄 License

[MIT](LICENSE)
