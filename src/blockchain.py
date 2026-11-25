"""
File: 4_blockchain.py
Role: Blockchain Certification Layer
Description:
    Creates a tamper-evident SHA-256 chained ledger that certifies every
    matching decision. Each block contains a hash of the input document,
    the matched fund, the similarity score, and the XAI explanation.

    Outputs:
        data/blockchain_ledger.json
"""

import os
import json
import hashlib
from datetime import datetime, timezone

os.makedirs("data", exist_ok=True)

GENESIS_HASH = "0" * 64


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


def certify_matches(plan_filename: str, plan_text: str,
                    matches: list[dict], xai_explanations: list[dict]) -> dict:
    """
    Certify a full matching session on the blockchain.

    Creates:
    - Block 0: Document registration (hash of input plan)
    - Block 1+: One block per matched fund with score + XAI explanation
    """
    ledger = []
    prev_hash = GENESIS_HASH
    idx = 0

    # Block 0: input document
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
        "chain_valid":   is_valid,
        "final_hash":    ledger[-1]["block_hash"],
        "ledger":        ledger,
    }

    with open("data/blockchain_ledger.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)

    print(f"✓ Blockchain: {len(ledger)} blocks, chain valid: {is_valid}")
    print(f"✓ Saved → data/blockchain_ledger.json")
    return result