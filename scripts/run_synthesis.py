#!/usr/bin/env python3
"""Run the evolutionary-synthesis arms against subq-savant-1.4.

Reads SUBQ_API_KEY ONLY from ~/.config/subq/env (KEY=VALUE lines, chmod
600; refuses group/world-readable). Never prints or writes the key.
Logs usage verbatim per call. Hard spend guard: --max-total-tokens
(default 15,000,000 tokens, about $3.00 at a $0.20/M-token upper bound; list price
is $0.10 / $0.01 cached / $0.50 per 1M, see scripts/spend.py) aborts before any call
that would exceed it.

Usage:
  python3 scripts/run_synthesis.py --dry-run
  python3 scripts/run_synthesis.py                # all 4 arms, live
  python3 scripts/run_synthesis.py --arm=full_detect

Outputs results/synthesis_<arm>.json with {prompt_file, prompt_sha256,
response, usage}. --dry-run never writes files.
"""
import hashlib
import json
import os
import pathlib
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
PACKED = ROOT / "packed"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

ENV_PATH = pathlib.Path.home() / ".config" / "subq" / "env"
API_URL = "https://api.subq.ai/v1/responses"
MODEL = "subq-savant-1.4"
DEFAULT_MAX_TOTAL_TOKENS = 15_000_000  # $3.00 at a $0.20/M upper bound


def load_key() -> str | None:
    try:
        st = os.stat(ENV_PATH)
    except FileNotFoundError:
        return None
    if st.st_mode & 0o077:
        print(f"REFUSING: {ENV_PATH} is group/world-readable (must be 600)", file=sys.stderr)
        sys.exit(2)
    key = None
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if line.startswith("SUBQ_API_KEY="):
            key = line.split("=", 1)[1].strip().strip("'\"")
    return key or None


def call_savant(key: str, user: str, max_output_tokens: int) -> dict:
    body = {"model": MODEL, "input": user, "max_output_tokens": max_output_tokens}
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.loads(resp.read().decode())


def extract_text(resp: dict) -> tuple[str, str]:
    parts = []
    reasoning = []
    for item in resp.get("output", []):
        if item.get("type") == "message":
            for c in item.get("content", []):
                if c.get("type") in ("output_text", "text"):
                    parts.append(c.get("text", ""))
        elif item.get("type") == "reasoning":
            for c in item.get("content", []) or []:
                if c.get("type") in ("reasoning_text", "text"):
                    reasoning.append(c.get("text", ""))
            if isinstance(item.get("summary"), list):
                for s in item["summary"]:
                    if isinstance(s, dict) and s.get("text"):
                        reasoning.append(s["text"])
    if parts:
        return "\n".join(parts), "text"
    if reasoning:
        # reasoning-only completion: keep it, marked, so the trace is
        # still inspectable (disclosed in results as response_kind).
        return "[reasoning-only completion]\n" + "\n".join(reasoning), "reasoning_only"
    return json.dumps(resp)[:4000], "raw_fallback"


def main() -> None:
    dry = "--dry-run" in sys.argv
    which = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--arm=")]
    max_total = DEFAULT_MAX_TOTAL_TOKENS
    for a in sys.argv[1:]:
        if a.startswith("--max-total-tokens="):
            max_total = int(a.split("=", 1)[1])

    spec = json.loads((PACKED / "prompts_synthesis.json").read_text())
    lineage = (ROOT / spec["lineage_context_file"]).read_text()
    arms = spec["arms"]
    names = which or list(arms.keys())
    for n in names:
        assert n in arms, f"unknown arm {n}; have {list(arms)}"

    key = None if dry else load_key()
    if not dry and not key:
        print("SUBQ-KEY-WAITING")
        return

    spent = 0
    for name in names:
        arm = arms[name]
        context = lineage if arm["context"] == "@lineage" else arm["context"]
        user = context + "\n\n" + arm["question"]
        prompt_file = spec["lineage_context_file"] if arm["context"] == "@lineage" \
            else "packed/prompts_synthesis.json#rag_context"
        sha = hashlib.sha256(user.encode()).hexdigest()
        est_in = max(1, len(user) // 4)
        entry = {"arm": name, "model": spec["model"], "prompt_file": prompt_file,
                 "prompt_sha256": sha, "context_chars": len(context),
                 "est_input_tokens": est_in, "max_output_tokens": arm["max_output_tokens"],
                 "response": None, "usage": None}
        if dry or key is None:
            print(f"arm {name}: DRY RUN - nothing written (would send ~{est_in} input tokens)")
        else:
            remaining = max_total - spent
            if est_in > remaining:
                print(f"arm {name}: SKIPPED - est {est_in} input tokens would exceed "
                      f"--max-total-tokens={max_total} (spent {spent})", file=sys.stderr)
                sys.exit(3)
            resp = call_savant(key, user, arm["max_output_tokens"])
            entry["response"], entry["response_kind"] = extract_text(resp)
            entry["usage"] = resp.get("usage")
            u = entry["usage"] or {}
            spent += u.get("total_tokens", 0)
            print(f"arm {name}: usage={json.dumps(u)} (running total {spent} tokens)")
            (OUT / f"synthesis_{name}.json").write_text(json.dumps(entry, indent=1))
            print(f"arm {name}: -> results/synthesis_{name}.json")
    print(f"total tokens this run: {spent} (guard {max_total})")
    if dry or key is None:
        print("SUBQ-KEY-WAITING")


if __name__ == "__main__":
    main()
