"""
File: 4_blockchain.py
Role: Blockchain Certification Layer
Description:
    Re-exports the SHA-256 chained ledger implementation from
    src/blockchain.py.

    (A module whose filename starts with a digit can't be the target of a
    normal `import` statement, e.g. in src/5_api.py, so the real logic is
    kept in src/blockchain.py as the single source of truth instead of being
    duplicated here. The two copies had already drifted: this file used to
    lack a guard against an empty top_sentences list that src/blockchain.py
    had — re-exporting instead of duplicating removes that class of bug.)

    Outputs:
        data/blockchain_ledger.json
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.blockchain import (  # noqa: E402,F401
    GENESIS_HASH,
    certify_matches,
    create_block,
    sha256_hash,
    verify_chain,
)
