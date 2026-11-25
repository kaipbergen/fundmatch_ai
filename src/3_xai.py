"""
File: 3_xai.py
Role: Explainable AI (XAI) Layer — CLI demo
Description:
    Runs the sentence-level ablation XAI layer against a sample municipal
    plan and its top matches. The implementation lives in src/xai.py — this
    numbered module only re-exports it and adds the demo script.

    (A module whose filename starts with a digit can't be the target of a
    normal `import` statement elsewhere in the codebase, so the real logic
    is kept in src/xai.py as the single source of truth instead of being
    duplicated here.)

    Run with: python src/3_xai.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.matcher import FundMatcher  # noqa: E402
from src.xai import explain_all_matches  # noqa: E402

if __name__ == "__main__":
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
