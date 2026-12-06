"""
File: 4_blockchain.py
Role: Blockchain Certification Layer
Description:
    Creates a tamper-evident SHA-256 chained ledger that certifies every
    matching decision. Each block contains a hash of the input document,
    the matched fund, the similarity score, and the XAI explanation.

    Every call to certify_matches() appends its blocks onto the existing
    ledger (instead of starting a fresh chain from genesis), so the ledger
    is a genuine running audit trail across matching sessions rather than
    a single-session snapshot that gets overwritten on the next request.

    Outputs:
        data/blockchain_ledger.json
"""

import os
import json
import hashlib
from datetime import datetime, timezone

os.makedirs("data", exist_ok=True)

GENESIS_HASH = "0" * 64
LEDGER_PATH = "data/blockchain_ledger.json"


def sha256_hash(data: dict) -> str:
    payload = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def create_block(index: int, record_type: str,
                 payload: dict, previous_hash: str) -> dict:
    payload_hash = sha256_hash(payload)
    header = {
        "index":         index,
        "timestamp":     datetime.now(timezone.utc).isoformat(),
        "record_type":   record_type,
        "payload_hash":  payload_hash,
        "previous_hash": previous_hash,
    }
    return {
        "header":     header,
        "block_hash": sha256_hash(header),
        "payload":    payload,
        "status":     "IMMUTABLE_RECORD_CREATED",
    }


def verify_chain(ledger: list) -> bool:
    for i, block in enumerate(ledger):
        if sha256_hash(block["header"]) != block["block_hash"]:
            return False
        if sha256_hash(block["payload"]) != block["header"]["payload_hash"]:
            return False
        expected = GENESIS_HASH if i == 0 else ledger[i-1]["block_hash"]
        if block["header"]["previous_hash"] != expected:
            return False
    return True


def _load_existing_ledger(ledger_path: str) -> list:
    """
    Load the ledger blocks to extend with this session's new ones.

    Returns an empty list (so the new blocks start a fresh chain from
    genesis) only if no ledger file exists yet, or the one on disk is
    missing/unreadable/structurally invalid. A *tampered* ledger (one that
    fails verify_chain but is otherwise well-formed) is still returned as-is
    and extended — silently discarding it on detected tampering would hide
    the very tampering this ledger exists to catch. verify_chain() on the
    combined chain will keep reporting chain_valid=False.
    """
    if not os.path.exists(ledger_path):
        return []
    try:
        with open(ledger_path, encoding="utf-8") as f:
            existing = json.load(f)
        ledger = existing["ledger"]
        if not isinstance(ledger, list):
            raise TypeError("ledger field is not a list")
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return []
    return ledger


def certify_matches(plan_filename: str, plan_text: str,
                    matches: list[dict], xai_explanations: list[dict],
                    ledger_path: str = LEDGER_PATH) -> dict:
    """
    Certify a matching session on the blockchain, appending onto the
    existing ledger rather than replacing it.

    Adds, on top of whatever blocks already exist:
    - One document-registration block (hash of the input plan)
    - One match-certification block per matched fund
    """
    ledger = _load_existing_ledger(ledger_path)
    prev_hash = ledger[-1]["block_hash"] if ledger else GENESIS_HASH
    idx = len(ledger)
    blocks_before = idx

    # Block: input document
    payload = {
        "action":        "DOCUMENT_REGISTERED",
        "filename":      plan_filename,
        "text_hash":     sha256_hash({"text": plan_text}),
        "char_count":    len(plan_text),
    }
    block = create_block(idx, "DOCUMENT_REGISTRATION", payload, prev_hash)
    ledger.append(block)
    prev_hash = block["block_hash"]
    idx += 1

    # One block per match
    for match, xai in zip(matches, xai_explanations):
        payload = {
            "action":           "MATCH_CERTIFIED",
            "fund_name":        match["fund_name"],
            "similarity_score": match["similarity_score"],
            "rank":             match["rank"],
            "xai_summary":      xai.get("plain_summary", ""),
            "top_sentence":     (xai.get("top_sentences") or [{}])[0].get("sentence", "")[:200] if xai.get("top_sentences") else "",
        }
        block = create_block(idx, "MATCH_CERTIFICATION", payload, prev_hash)
        ledger.append(block)
        prev_hash = block["block_hash"]
        idx += 1

    is_valid = verify_chain(ledger)

    result = {
        "total_blocks":  len(ledger),
        "new_blocks":    len(ledger) - blocks_before,
        "chain_valid":   is_valid,
        "final_hash":    ledger[-1]["block_hash"],
        "ledger":        ledger,
    }

    with open(ledger_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)

    print(f"✓ Blockchain: {len(ledger)} blocks total ({result['new_blocks']} new), chain valid: {is_valid}")
    print(f"✓ Saved → {ledger_path}")
    return result


def ledger_history(ledger_path: str = LEDGER_PATH) -> list:
    """
    Summarize the persisted ledger into one entry per certified matching
    session (one DOCUMENT_REGISTRATION block plus the MATCH_CERTIFICATION
    blocks that follow it), so the audit trail can be browsed without
    having to parse raw blocks.

    Returns an empty list if no ledger has been persisted yet.
    """
    ledger = _load_existing_ledger(ledger_path)
    sessions = []
    current = None

    for block in ledger:
        record_type = block["header"]["record_type"]
        if record_type == "DOCUMENT_REGISTRATION":
            current = {
                "filename":   block["payload"]["filename"],
                "timestamp":  block["header"]["timestamp"],
                "char_count": block["payload"]["char_count"],
                "matches":    [],
            }
            sessions.append(current)
        elif record_type == "MATCH_CERTIFICATION" and current is not None:
            current["matches"].append({
                "rank":             block["payload"]["rank"],
                "fund_name":        block["payload"]["fund_name"],
                "similarity_score": block["payload"]["similarity_score"],
            })

    return sessions


def paginated_ledger_history(limit: int = 50, offset: int = 0,
                             ledger_path: str = LEDGER_PATH) -> dict:
    """
    Page through ledger_history() for ledgers that have grown too large to
    return in a single response.

    `offset`/`limit` apply to the chronological (oldest-first) session list
    that ledger_history() already produces. Returns a dict with the slice
    plus enough metadata (`total`) for a caller to know whether there are
    more sessions to fetch.
    """
    if limit < 1:
        raise ValueError("limit must be >= 1")
    if offset < 0:
        raise ValueError("offset must be >= 0")

    sessions = ledger_history(ledger_path)
    return {
        "total":    len(sessions),
        "limit":    limit,
        "offset":   offset,
        "sessions": sessions[offset:offset + limit],
    }