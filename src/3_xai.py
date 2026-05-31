"""
File: 3_xai.py
Role: Explainable AI (XAI) Layer
Description:
    Generates faithful, token-level explanations for why a municipal plan
    matched a specific EU fund. Uses a masking/ablation approach on sentence
    embeddings: measures how much each sentence in the plan contributes to
    the similarity score with the matched fund.

    This is the correct XAI approach for NLP document matching:
    - Input: plan text + matched fund text
    - Method: sentence-level SHAP-inspired ablation
    - Output: ranked sentences by importance + visual explanation

    Outputs:
        outputs/xai_report.json   – per-match XAI explanations
"""

import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer

os.makedirs("outputs", exist_ok=True)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two normalized vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def explain_match(plan_text: str, fund_text: str, fund_name: str,
                  model: SentenceTransformer, top_n: int = 5) -> dict:
    """
    Explain why a municipal plan matched a fund using sentence-level ablation.

    Method:
    1. Compute baseline similarity: full plan vs fund
    2. For each sentence in the plan, compute similarity WITHOUT that sentence
    3. Importance = baseline - ablated_score (drop when sentence is removed)
    4. Sentences with highest importance drove the match most

    Parameters
    ----------
    plan_text : str
    fund_text : str
    fund_name : str
    model : SentenceTransformer
    top_n : int  Number of top sentences to return

    Returns
    -------
    dict with baseline_score, top_sentences, explanation
    """
    # Split plan into sentences
    sentences = [s.strip() for s in plan_text.replace("\n", " ").split(".")
                 if len(s.strip()) > 20]

    if not sentences:
        return {"error": "Plan text too short to explain"}

    # Encode full plan and fund
    fund_vec = model.encode([fund_text], normalize_embeddings=True)[0]
    full_plan_vec = model.encode([plan_text], normalize_embeddings=True)[0]
    baseline_score = cosine_similarity(full_plan_vec, fund_vec)

    # Ablation: remove one sentence at a time
    importances = []
    for i, sent in enumerate(sentences):
        ablated = " ".join(s for j, s in enumerate(sentences) if j != i)
        if not ablated.strip():
            continue
        ablated_vec = model.encode([ablated], normalize_embeddings=True)[0]
        ablated_score = cosine_similarity(ablated_vec, fund_vec)
        importance = baseline_score - ablated_score
        importances.append({
            "sentence":   sent,
            "importance": round(float(importance), 5),
            "direction":  "↑ supports match" if importance > 0 else "↓ hurts match",
        })

    # Sort by absolute importance
    importances.sort(key=lambda x: abs(x["importance"]), reverse=True)
    top_sentences = importances[:top_n]

    # Build plain-language summary
    top_positive = [s["sentence"][:80] for s in top_sentences
                    if s["importance"] > 0][:2]
    summary = (
        f"Match score: {baseline_score:.1%}. "
        f"The match is primarily driven by: "
        + ("; ".join(f'\"{s}...\"' for s in top_positive)
           if top_positive else "overall semantic alignment") + "."
    )

    return {
        "fund_name":       fund_name,
        "baseline_score":  round(baseline_score, 4),
        "top_sentences":   top_sentences,
        "plain_summary":   summary,
    }


def explain_all_matches(plan_text: str, matches: list[dict],
                        model_name: str = "all-MiniLM-L6-v2") -> list[dict]:
    """
    Generate XAI explanations for all matched funds.

    Parameters
    ----------
    plan_text : str
    matches : list of dicts from FundMatcher.match()
    model_name : str

    Returns
    -------
    List of XAI explanation dicts
    """
    model = SentenceTransformer(model_name)
    explanations = []

    for match in matches:
        print(f"  Explaining: {match['fund_name']}...")
        xai = explain_match(
            plan_text=plan_text,
            fund_text=match["fund_text"],
            fund_name=match["fund_name"],
            model=model,
        )
        xai["similarity_score"] = match["similarity_score"]
        xai["rank"] = match["rank"]
        explanations.append(xai)

    # Save
    with open("outputs/xai_report.json", "w", encoding="utf-8") as f:
        json.dump(explanations, f, indent=2, ensure_ascii=False)
    print("✓ XAI report saved → outputs/xai_report.json")

    return explanations


if __name__ == "__main__":
    from src.matcher import FundMatcher

    sample_plan = """
    The Municipality of Florence presents its 2024-2030 Strategic Development Plan.
    Our city prioritizes education excellence, university partnerships, and research
    innovation. We aim to strengthen vocational training programs, support young
    people entering the workforce, and improve digital skills across all age groups.
    The plan also includes social inclusion measures for migrants and disadvantaged
    communities, alongside investments in cultural heritage and sustainable urban
    mobility through electric public transport.
    """

    matcher = FundMatcher()
    matches = matcher.match(sample_plan, top_k=3)

    print("\nGenerating XAI explanations...")
    explanations = explain_all_matches(sample_plan, matches)

    for xai in explanations:
        print(f"\n#{xai['rank']} {xai['fund_name']}")
        print(f"   {xai['plain_summary']}")
        print("   Top sentences:")
        for s in xai["top_sentences"][:3]:
            print(f"     {s['direction']} ({s['importance']:+.4f}): {s['sentence'][:70]}...")
