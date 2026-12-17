"""
File: 5_api.py
Role: FastAPI Backend
Description:
    REST API that exposes the FundMatch AI pipeline as an HTTP service.
    Accepts a municipal plan as text or PDF upload, runs the full pipeline
    (semantic matching → XAI → blockchain), and returns structured results.

    Endpoints:
        POST /match/text   – match from plain text input
        POST /match/pdf    – match from PDF file upload
        GET  /health       – health check
        GET  /funds        – list all indexed EU funds
        GET  /audit/history – paginated blockchain audit trail

    Run with: uvicorn src.5_api:app --reload
"""

import os
import json
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.matcher import FundMatcher
from src.xai import explain_all_matches
from src.blockchain import certify_matches, paginated_ledger_history

try:
    import PyPDF2
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

app = FastAPI(
    title="FundMatch AI",
    description="Semantic matching of municipal development plans to EU funding calls",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load matcher once at startup
matcher = None

@app.on_event("startup")
async def startup():
    global matcher
    matcher = FundMatcher()


# The XAI layer re-encodes the plan once per sentence per matched fund
# (see src/xai.py's ablation loop), so an unbounded plan_text turns one
# request into an unbounded number of model calls. 20,000 characters is
# roughly 3,000-4,000 words -- generous for a real municipal development
# plan summary -- while keeping a single request's work bounded.
MAX_PLAN_TEXT_CHARS = 20_000
MAX_PDF_UPLOAD_BYTES = 10 * 1024 * 1024  # 10MB


class TextMatchRequest(BaseModel):
    plan_text: str = Field(..., max_length=MAX_PLAN_TEXT_CHARS)
    top_k: int = Field(default=3, ge=1)
    filename: str = "plan.txt"


def run_pipeline(plan_text: str, filename: str, top_k: int = 3) -> dict:
    """Run the full matching pipeline."""
    matches = matcher.match(plan_text, top_k=top_k)
    xai = explain_all_matches(plan_text, matches)
    blockchain = certify_matches(filename, plan_text, matches, xai)

    return {
        "filename":         filename,
        "matches":          [
            {
                "rank":             m["rank"],
                "fund_name":        m["fund_name"],
                "similarity_score": m["similarity_score"],
                "similarity_pct":   m["similarity_pct"],
                "explanation":      m["explanation"],
                "fund_description": m["fund_text"],
                "xai": {
                    "plain_summary": x.get("plain_summary"),
                    "top_sentences": x.get("top_sentences", [])[:3],
                },
            }
            for m, x in zip(matches, xai)
        ],
        "blockchain": {
            "total_blocks": blockchain["total_blocks"],
            "new_blocks":   blockchain["new_blocks"],
            "chain_valid":  blockchain["chain_valid"],
            "final_hash":   blockchain["final_hash"],
        },
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": matcher is not None}


@app.get("/funds")
def list_funds():
    with open("data/faiss_index/metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)
    return {"funds": [{"name": m["name"], "description": m["text"]} for m in metadata]}


@app.get("/audit/history")
def audit_history(limit: int = Query(default=50, ge=1, le=500),
                  offset: int = Query(default=0, ge=0)):
    """Page through the certified matching sessions recorded on the
    blockchain ledger so far (see src.blockchain.paginated_ledger_history)."""
    return paginated_ledger_history(limit=limit, offset=offset)


@app.post("/match/text")
def match_text(request: TextMatchRequest):
    if not request.plan_text.strip():
        raise HTTPException(400, "plan_text cannot be empty")
    return run_pipeline(request.plan_text, request.filename, request.top_k)


@app.post("/match/pdf")
async def match_pdf(file: UploadFile = File(...), top_k: int = Query(default=3, ge=1)):
    if not PDF_SUPPORT:
        raise HTTPException(500, "PyPDF2 not installed")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")

    content = await file.read()
    if len(content) > MAX_PDF_UPLOAD_BYTES:
        raise HTTPException(
            400,
            f"PDF exceeds the {MAX_PDF_UPLOAD_BYTES // (1024 * 1024)}MB upload limit",
        )

    import io
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(content))
        text = " ".join(page.extract_text() or "" for page in reader.pages)
    except Exception:
        # A ".pdf"-named upload isn't guaranteed to be a well-formed PDF
        # (corrupt file, wrong content type, truncated upload); PyPDF2
        # raises on malformed structure, which would otherwise surface as
        # a raw 500 instead of a client error.
        raise HTTPException(400, "Could not read the uploaded file as a PDF")

    if len(text.strip()) < 50:
        raise HTTPException(400, "Could not extract text from PDF")

    return run_pipeline(text, file.filename, top_k)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.5_api:app", host="0.0.0.0", port=8000, reload=True)
