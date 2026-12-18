#!/usr/bin/env python3
"""Pack the context-size ladder: the same cycle-detection question over windows of the lineage.

The head-to-head in this repo compares one full-lineage call (122K tokens) with one 5-neighbor
retrieval call (5K tokens). Those two points do not show where retrieval stops being enough. The
ladder asks the same question with 12.5%, 25% and 50% of the 960 runs in the window, chosen two ways:

  random   a seeded random sample of runs (what a window that knows nothing about the question holds)
  bm25     the runs a BM25 retriever ranks highest for the question (what a retrieval pipeline holds)

Windows are sized by rendered bytes, the same measure as the full pack, and laid out like the full
lineage. The question says the window is partial; the existing rag_detect arm's question calls its
5K-token context "the COMPLETE measured lineage", which is wrong for that arm (see the README).

  packed/prompts_ladder.json   per arm: policy, fraction, the run keys in the window, the question

Writes no context; scripts/run_ladder.py rebuilds each window from the keys. Pure stdlib, deterministic.
"""
import json
import math
import pathlib
import random
import re
from collections import Counter

import pack_synthesis as ps

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "packed" / "prompts_ladder.json"

MODEL = "subq-savant-1.4"
FRACTIONS = {"p125": 0.125, "p25": 0.25, "p50": 0.5, "p75": 0.75}
POLICIES = ("random", "bm25")
SEED = 20261217
SEED_B = 20261218
QUERY = ("dead end cycle oscillation recurring failure repeated across generations never passes "
         "flips pass fail same error mismatch")
BM25_K1, BM25_B = 1.5, 0.75

QUESTION_HEAD = """TASK A - CROSS-GENERATION DEAD-END CYCLE DETECTION.
The context above is a WINDOW of {n} of the 960 measured runs of four consecutive SelfForge
generations (keys 'gXX-N'); the other runs are not shown, so a cycle may be only partly visible.
Using ONLY what is in this context, detect cross-generation oscillation and dead-end cycles. """


def question(n_runs: int) -> str:
    """The detection question of the full arm, with the first paragraph changed to describe a window."""
    tail = ps.DETECT_TASK.split("Report each cycle", 1)[1]
    return QUESTION_HEAD.format(n=n_runs) + "Report each cycle" + tail


def tokens(text: str) -> list:
    return re.findall(r"[a-z0-9_]+", text.lower())


def bm25_ranking(docs: dict, query: str) -> list:
    """Run keys ordered best first. Ties break on the key so the order is reproducible."""
    toks = {k: tokens(t) for k, t in docs.items()}
    avg = sum(len(t) for t in toks.values()) / len(toks)
    df = Counter(w for t in toks.values() for w in set(t))
    n = len(toks)
    scores = {}
    for key, t in toks.items():
        tf = Counter(t)
        s = 0.0
        for w in set(tokens(query)):
            if w not in tf:
                continue
            idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * tf[w] * (BM25_K1 + 1) / (tf[w] + BM25_K1 * (1 - BM25_B + BM25_B * len(t) / avg))
        scores[key] = s
    return sorted(scores, key=lambda k: (-scores[k], k))


def take_to_budget(order: list, sizes: dict, budget: int) -> list:
    """The first runs of `order` whose rendered bytes reach `budget`; always at least one run."""
    chosen, total = [], 0
    for key in order:
        if chosen and total >= budget:
            break
        chosen.append(key)
        total += sizes[key]
    return chosen


def build() -> dict:
    data = ps.load()
    runs = {r["_key"]: r for g in ps.GENS for r in data[g]}
    docs = {k: ps.render_run(r) for k, r in runs.items()}
    sizes = {k: len(t.encode()) for k, t in docs.items()}
    total = sum(sizes.values())
    shuffled = sorted(runs)
    random.Random(SEED).shuffle(shuffled)
    orders = {"random": shuffled, "bm25": bm25_ranking(docs, QUERY)}
    arms = {}
    for policy in POLICIES:
        for tag, frac in FRACTIONS.items():
            chosen = sorted(take_to_budget(orders[policy], sizes, int(total * frac)))
            arms[f"ladder_{policy}_{tag}"] = {
                "policy": policy,
                "fraction": frac,
                "n_runs": len(chosen),
                "rendered_bytes": sum(sizes[k] for k in chosen),
                "keys": chosen,
                "question": question(len(chosen)),
                "max_output_tokens": 60000,
            }
    shuffled_b = sorted(runs)
    random.Random(SEED_B).shuffle(shuffled_b)
    for tag in ("p50", "p75"):
        frac = FRACTIONS[tag]
        chosen = sorted(take_to_budget(shuffled_b, sizes, int(total * frac)))
        arms[f"ladder_random_s2_{tag}"] = {
            "policy": "random_s2",
            "fraction": frac,
            "n_runs": len(chosen),
            "rendered_bytes": sum(sizes[k] for k in chosen),
            "keys": chosen,
            "question": question(len(chosen)),
            "max_output_tokens": 60000,
        }
    for g in ("g32", "g34"):
        keys = sorted(k for k in runs if k.startswith(g + "-"))
        nbytes = sum(sizes[k] for k in keys)
        arms[f"ladder_{g}_only"] = {
            "policy": g,
            "fraction": nbytes / total,
            "n_runs": len(keys),
            "rendered_bytes": nbytes,
            "keys": keys,
            "question": question(len(keys)),
            "max_output_tokens": 60000,
        }
    keys = sorted(runs)
    arms["ladder_rev_full"] = {
        "policy": "rev_full",
        "fraction": 1.0,
        "n_runs": len(keys),
        "rendered_bytes": total,
        "keys": keys,
        "gen_order": list(reversed(ps.GENS)),
        "question": question(len(keys)),
        "max_output_tokens": 60000,
    }
    for tag, gens in (("outer", ("g32", "g34")), ("inner", ("g33", "g331"))):
        keys = sorted(k for k in runs if k.split("-")[0] in gens)
        nbytes = sum(sizes[k] for k in keys)
        arms[f"ladder_pair_{tag}"] = {
            "policy": f"pair_{tag}",
            "fraction": nbytes / total,
            "n_runs": len(keys),
            "rendered_bytes": nbytes,
            "keys": keys,
            "question": question(len(keys)),
            "max_output_tokens": 60000,
        }
    return {"model": MODEL, "seed": SEED, "seed_b": SEED_B, "query": QUERY,
            "full_rendered_bytes": total, "arms": arms}


def context_for(arm: dict, data: dict) -> str:
    """The window of `data` that `arm` names."""
    return ps.build_lineage_pack(data, keep=set(arm["keys"]), gens=arm.get("gen_order"))


def main() -> None:
    spec = build()
    OUT.write_text(json.dumps(spec, indent=1) + "\n")
    for name, arm in spec["arms"].items():
        print(f"{name}: {arm['n_runs']} runs, {arm['rendered_bytes']:,} bytes "
              f"({arm['rendered_bytes'] / spec['full_rendered_bytes']:.1%} of the lineage)")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
