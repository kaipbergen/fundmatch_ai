"""
File: 2_matcher.py
Role: Semantic Document Matching (RAG Pipeline) — CLI demo
Description:
    Runs the matching pipeline against a sample municipal plan from the
    command line. The implementation lives in src/matcher.py — this numbered
    module only re-exports it and adds the demo script.

    (A module whose filename starts with a digit can't be the target of a
    normal `import` statement, e.g. in src/5_api.py, so the real logic is
    kept in src/matcher.py as the single source of truth instead of being
    duplicated here.)

    Run with: python src/2_matcher.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.matcher import FundMatcher  # noqa: E402

if __name__ == "__main__":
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
