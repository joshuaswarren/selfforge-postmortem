#!/usr/bin/env python3
"""Run the context-size ladder against subq-savant-1.4. This spends money.

    python3 scripts/run_ladder.py --dry-run                      # sizes and worst-case cost, no call
    python3 scripts/run_ladder.py --confirm-spend                # all six arms, live
    python3 scripts/run_ladder.py --confirm-spend --arm=ladder_bm25_p25

A live call needs --confirm-spend: the flag is the explicit decision to spend. The key is read
from ~/.config/subq/env (see run_synthesis.py). Output: results/<arm>.json (arm names start with
"ladder_") with the verbatim response and usage, in the same shape as results/synthesis_<arm>.json.
"""
import hashlib
import json
import pathlib
import sys

import pack_ladder
import pack_synthesis as ps
import run_synthesis as rs
from spend import USD_PER_M_INPUT, USD_PER_M_OUTPUT

ROOT = pathlib.Path(__file__).resolve().parent.parent
# Measured on the full lineage: 122,454 input tokens for 341,173 bytes.
TOKENS_PER_BYTE = 122_454 / 341_173


def worst_case_usd(context_bytes: int, max_output_tokens: int) -> float:
    return (context_bytes * TOKENS_PER_BYTE * USD_PER_M_INPUT + max_output_tokens * USD_PER_M_OUTPUT) / 1e6


def main() -> None:
    dry = "--dry-run" in sys.argv
    confirmed = "--confirm-spend" in sys.argv
    wanted = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--arm=")]
    tag = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--tag=")), "")
    spec = json.loads((ROOT / "packed" / "prompts_ladder.json").read_text())
    names = wanted or list(spec["arms"])
    for name in names:
        assert name in spec["arms"], f"unknown arm {name}; have {list(spec['arms'])}"
    data = ps.load()
    jobs = []
    for name in names:
        arm = spec["arms"][name]
        user = pack_ladder.context_for(arm, data) + "\n\n" + arm["question"]
        jobs.append((name, arm, user))
    worst = sum(worst_case_usd(len(user.encode()), arm["max_output_tokens"]) for _, arm, user in jobs)
    for name, arm, user in jobs:
        print(f"{name}: {arm['n_runs']} runs, ~{int(len(user.encode()) * TOKENS_PER_BYTE):,} input tokens")
    print(f"worst case at list price: ${worst:.2f} for {len(jobs)} calls")
    if dry:
        return
    if not confirmed:
        sys.exit("refusing to spend: pass --confirm-spend")
    key = rs.load_key()
    if not key:
        sys.exit("no key in ~/.config/subq/env")
    for name, arm, user in jobs:
        resp = rs.call_savant(key, user, arm["max_output_tokens"])
        text, kind = rs.extract_text(resp)
        stem = f"{name}_{tag}" if tag else name
        entry = {"arm": stem, "model": spec["model"], "policy": arm["policy"], "fraction": arm["fraction"],
                 "n_runs": arm["n_runs"], "prompt_sha256": hashlib.sha256(user.encode()).hexdigest(),
                 "max_output_tokens": arm["max_output_tokens"], "response": text, "response_kind": kind,
                 "usage": resp.get("usage")}
        (rs.OUT / f"{stem}.json").write_text(json.dumps(entry, indent=1))
        print(f"{stem}: usage={json.dumps(entry['usage'])}")


if __name__ == "__main__":
    main()
