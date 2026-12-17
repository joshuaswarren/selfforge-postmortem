#!/usr/bin/env python3
"""One ledger for every live Savant call in this repo.

Reads the `usage` block each live run stored in results/*.json and prices it at SubQ's published list
price. Before this file the repo stated three different token totals in three places and called the
spend "$0 at list price"; Savant was free to use only until 2026-12-13, and its list price is not zero.

    python3 scripts/spend.py            # print the ledger
    python3 scripts/spend.py --write    # write results/spend.json

Price source: https://docs.subq.ai/using-the-api/release-notes (2026-11-11 entry): input $0.10 per 1M
tokens, cached input $0.01, output $0.50. `cached_tokens` is a subset of `input_tokens`; reasoning
tokens are part of `output_tokens`.
"""
import glob
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

USD_PER_M_INPUT = 0.10
USD_PER_M_CACHED_INPUT = 0.01
USD_PER_M_OUTPUT = 0.50
# results/synthesis.json repeats the four synthesis_*.json usages; counting it would double them.
AGGREGATES = {"synthesis.json", "spend.json"}


def _usages(node, found):
    if isinstance(node, dict):
        if "input_tokens" in node and "output_tokens" in node:
            found.append(node)
            return
        for value in node.values():
            _usages(value, found)
    elif isinstance(node, list):
        for value in node:
            _usages(value, found)


def price(input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
    fresh = input_tokens - cached_tokens
    return (fresh * USD_PER_M_INPUT + cached_tokens * USD_PER_M_CACHED_INPUT
            + output_tokens * USD_PER_M_OUTPUT) / 1_000_000


def ledger() -> dict:
    files = {}
    for path in sorted(glob.glob(str(RESULTS / "*.json"))):
        name = pathlib.Path(path).name
        if name in AGGREGATES:
            continue
        found: list = []
        _usages(json.loads(pathlib.Path(path).read_text()), found)
        if not found:
            continue
        inp = sum(u["input_tokens"] for u in found)
        cached = sum((u.get("input_tokens_details") or {}).get("cached_tokens", 0) for u in found)
        out = sum(u["output_tokens"] for u in found)
        files[name] = {"calls": len(found), "input_tokens": inp, "cached_tokens": cached,
                       "output_tokens": out, "usd": round(price(inp, cached, out), 6)}
    inp = sum(f["input_tokens"] for f in files.values())
    cached = sum(f["cached_tokens"] for f in files.values())
    out = sum(f["output_tokens"] for f in files.values())
    return {
        "prices_usd_per_million": {"input": USD_PER_M_INPUT, "cached_input": USD_PER_M_CACHED_INPUT,
                                   "output": USD_PER_M_OUTPUT},
        "price_source": "https://docs.subq.ai/using-the-api/release-notes",
        "files": files,
        "calls": sum(f["calls"] for f in files.values()),
        "input_tokens": inp,
        "cached_tokens": cached,
        "output_tokens": out,
        "total_tokens": inp + out,
        "usd_at_list_price": round(price(inp, cached, out), 4),
    }


def main() -> None:
    data = ledger()
    if "--write" in sys.argv:
        (RESULTS / "spend.json").write_text(json.dumps(data, indent=1) + "\n")
        print("wrote results/spend.json")
    print(f"{data['calls']} live calls: {data['input_tokens']:,} input ({data['cached_tokens']:,} cached) + "
          f"{data['output_tokens']:,} output = {data['total_tokens']:,} tokens, "
          f"${data['usd_at_list_price']} at list price")


if __name__ == "__main__":
    main()
