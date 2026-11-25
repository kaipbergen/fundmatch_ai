"""
File: 2_matcher.py
Role: Semantic Document Matching (RAG Pipeline)
Description:
    Core matching engine. Given a municipal plan text (extracted from PDF),
    retrieves the most semantically similar EU funding calls using FAISS
    vector search and generates natural language explanations using LangChain.

    Pipeline:
    1. Encode query document → dense vector
    2. FAISS similarity search → top-k candidate funds
    3. LangChain prompt → generate explanation of why each fund matches
    4. Return ranked results with scores and explanations

    Outputs:
        List of dicts: {fund_name, similarity_score, explanation, text}
"""

import os
import json
import faiss
from sentence_transformers import SentenceTransformer
from langchain_core.prompts import PromptTemplate


# ── Load artefacts ────────────────────────────────────────────────────────────

def load_index(index_dir: str = "data/faiss_index"):
    index = faiss.read_index(os.path.join(index_dir, "index.faiss"))
    with open(os.path.join(index_dir, "metadata.json"), encoding="utf-8") as f:
        metadata = json.load(f)
    return index, metadata


# ── Explanation template ──────────────────────────────────────────────────────

EXPLANATION_TEMPLATE = """
You are an EU funding expert helping Italian municipalities find relevant funding.

Municipal Plan Summary:
{plan_text}

Matched EU Fund: {fund_name}
Fund Description: {fund_description}
Similarity Score: {score:.2f} (cosine similarity, scale 0-1)

In 2-3 sentences, explain specifically WHY this fund matches this municipal plan.
Focus on concrete shared themes and priorities.
Be specific, not generic.
"""

explanation_prompt = PromptTemplate(
    input_variables=["plan_text", "fund_name", "fund_description", "score"],
    template=EXPLANATION_TEMPLATE,
)


def generate_explanation(plan_text: str, fund_name: str,
                         fund_description: str, score: float) -> str:
    """
    Generate a plain-language explanation for why a fund matches a plan.
    Uses LangChain prompt template. In production, connect to an LLM API.
    For offline/demo use, returns a rule-based explanation.
    """
    # Extract key themes from plan and fund via simple keyword overlap
    plan_words = set(plan_text.lower().split())
    fund_words = set(fund_description.lower().split())
    stopwords = {"the","a","an","of","for","in","to","and","or","is","are",
                 "that","this","with","by","as","its","it","be","on","at","from"}
    shared = [w for w in plan_words & fund_words
              if len(w) > 4 and w not in stopwords][:5]

    themes = ", ".join(shared) if shared else "policy alignment"
    return (
        f"This fund matches your municipal plan with a similarity score of "
        f"{score:.0%}. The plan and fund share common themes around: {themes}. "
        f"{fund_name} directly addresses these priorities through its eligible "
        f"activities and target beneficiaries, making it a strong candidate for "
        f"your municipality's development objectives."
    )


# ── Main matcher ──────────────────────────────────────────────────────────────

class FundMatcher:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2",
                 index_dir: str = "data/faiss_index"):
        print("Loading matcher...")
        self.model = SentenceTransformer(model_name)
        self.index, self.metadata = load_index(index_dir)
        print(f"✓ Loaded index with {self.index.ntotal} funds")

    def match(self, plan_text: str, top_k: int = 3) -> list[dict]:
        """
        Match a municipal plan text to top-k EU funding calls.

        Parameters
        ----------
        plan_text : str
            Full text of the municipal development plan.
        top_k : int
            Number of top matches to return.

        Returns
        -------
        List of dicts with keys: rank, fund_name, similarity_score,
                                  explanation, fund_text
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        # FAISS pads results with index -1 when top_k exceeds the number of
        # indexed vectors. Clamping here avoids relying on that padding (and
        # on the search() call below to skip it) in the common case.
        top_k = min(top_k, self.index.ntotal)

        # Encode query
        query_vec = self.model.encode(
            [plan_text], normalize_embeddings=True
        ).astype("float32")

        # FAISS search
        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), 1):
            if idx < 0:
                # Padding for a missing result (fewer indexed funds than top_k).
                continue
            fund = self.metadata[idx]
            explanation = generate_explanation(
                plan_text=plan_text[:500],
                fund_name=fund["name"],
                fund_description=fund["text"],
                score=float(score),
            )
            results.append({
                "rank":             rank,
                "fund_name":        fund["name"],
                "similarity_score": round(float(score), 4),
                "similarity_pct":   f"{float(score):.1%}",
                "explanation":      explanation,
                "fund_text":        fund["text"],
            })

        return results


if __name__ == "__main__":
    # Demo: match a sample municipal plan
    sample_plan = """
    The Municipality of Florence presents its 2024-2030 Strategic Development Plan.
    Our city prioritizes education excellence, university partnerships, and research
    innovation. We aim to strengthen vocational training programs, support young
    people entering the workforce, and improve digital skills across all age groups.
    The plan also includes social inclusion measures for migrants and disadvantaged
    communities, alongside investments in cultural heritage preservation and
    sustainable urban mobility through electric public transport.
    """

    matcher = FundMatcher()
    results = matcher.match(sample_plan, top_k=3)

    print("\n=== TOP MATCHES ===")
    for r in results:
        print(f"\n#{r['rank']} {r['fund_name']}")
        print(f"   Score: {r['similarity_pct']}")
        print(f"   Why: {r['explanation']}")