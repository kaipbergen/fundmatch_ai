# FundMatch AI 🇪🇺

**Semantic matching of Italian municipal development plans to EU funding calls using NLP, RAG, and XAI.**

## Overview

FundMatch AI helps Italian municipalities identify the most relevant EU funding programmes for their development plans. Given a municipal plan (PDF or text), the system:

1. **Embeds** the document using sentence-transformers (`all-MiniLM-L6-v2`)
2. **Searches** a FAISS vector index of 12 EU funding programmes for semantic matches
3. **Explains** each match using sentence-level ablation XAI (which sentences in the plan drove the match)
4. **Certifies** the full pipeline with a SHA-256 chained blockchain ledger

## Architecture

```
Municipal Plan (PDF/text)
        │
        ▼
Sentence Embeddings (sentence-transformers)
        │
        ▼
FAISS Vector Search → Top-3 EU Funds
        │
        ▼
XAI: Sentence-level Ablation (which sentences drove the match)
        │
        ▼
FastAPI Response + Blockchain Certification
```

## Tech Stack

- **NLP**: `sentence-transformers`, `faiss-cpu`, `langchain`
- **XAI**: Sentence-level ablation (masking approach)
- **Backend**: `FastAPI`, `uvicorn`
- **Blockchain**: SHA-256 chained ledger with tamper detection

## Quick Start

```bash
pip install -r requirements.txt

# 1. Build the FAISS index from EU fund descriptions
python src/1_build_index.py

# 2. Run the API
uvicorn src.5_api:app --reload

# 3. Match a municipal plan
curl -X POST http://localhost:8000/match/text \
  -H "Content-Type: application/json" \
  -d '{"plan_text": "Our municipality focuses on education, digital skills training, and social inclusion for migrants...", "top_k": 3}'
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/match/text` | Match from plain text |
| `POST` | `/match/pdf` | Match from PDF upload |
| `GET` | `/funds` | List all indexed EU funds |
| `GET` | `/health` | Health check |

## Example Response

```json
{
  "matches": [
    {
      "rank": 1,
      "fund_name": "Erasmus+ – Education, Training, Youth and Sport",
      "similarity_pct": "84.2%",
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
    "chain_valid": true
  }
}
```

## EU Funds Indexed

Horizon Europe, ERDF, ESF+, Cohesion Fund, LIFE Programme, Erasmus+, JTF, CEF, EAFRD, AMIF, InvestEU, EU4Health

## Why This Approach

Unlike classification on synthetic data, this system:
- Works on **real text documents** (actual municipal plans, real EU programme descriptions)
- Uses **semantic similarity** — no labels needed, no circular reference
- Provides **sentence-level XAI** — explains exactly which parts of the plan drove each match
- Is **production-ready** — REST API, PDF upload, blockchain audit trail
