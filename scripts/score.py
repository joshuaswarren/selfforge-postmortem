#!/usr/bin/env python3
"""Score prediction arms against the Gen-3.2 answer key.

Parses per-run verdicts from results/<arm>.json responses. Accepted line
formats (Savant drifts): `N: PASS`, `run N: FAIL`, `opt-NNN: PASS`.
For the 5-probe arms (small/rag) only those runs are scored.

Writes results/scores.json and prints a table.
"""
import json
import os
import pathlib
import re


HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "results"
DATA = pathlib.Path(os.environ.get("SF_DATA", pathlib.Path(__file__).resolve().parents[1] / "data"))
KEY = json.loads((HERE.parent / "packed" / "answer_key.json").read_text())
TRUTH = {int(k): v for k, v in KEY["per_task"].items()}

# STRICT rubric: the prompt asks for "numerically correct AND >=1.5x".
# Ground truth under that definition = runs with measured speedup >= 1.5
# (the 76 rows that carry real timing receipts; every non-timed row
# either never ran or failed below the bar).
ROWS = [json.loads(l) for l in (DATA / "evalg32_v4_all.jsonl").open()]
STRICT = {i: isinstance(r.get("speedup"), (int, float)) and r["speedup"] >= 1.5
          for i, r in enumerate(ROWS)}
STRICT_TOTAL = sum(STRICT.values())

LINE = re.compile(
    r"(?:run\s+)?(?:#|opt-)?(\d{1,3})\s*[:.)-]\s*(PASS|FAIL|pass|fail)\b"
)
TOTAL = re.compile(r"TOTAL\s*[:=]?\s*(\d{1,3})\s*/\s*240", re.I)


def predictions(text: str) -> dict[int, bool]:
    out = {}
    for m in LINE.finditer(text):
        idx = int(m.group(1))
        if idx <= 240:
            out[idx] = m.group(2).upper() == "PASS"
    return out


def score_arm(name: str) -> dict:
    arm = json.loads((OUT / f"{name}.json").read_text())
    resp = "\n".join(p["response"] or "" for p in arm["prompts"])
    pred = predictions(resp)
    # probe arms answer with task ids or run numbers; remap probe ids
    if name in ("small", "rag"):
        probe_ids = [int(p["id"].split("-")[-1]) for p in arm["prompts"]]
        if not set(pred) & set(probe_ids) and len(pred) == len(probe_ids):
            pred = {probe_ids[k]: v for k, v in sorted(pred.items())}
    scored = {i: (pred[i] == TRUTH[i]) for i in pred if i in TRUTH}
    acc = sum(scored.values()) / len(scored) if scored else 0.0
    strict_scored = {i: (pred[i] == STRICT[i]) for i in pred if i in STRICT}
    strict_acc = sum(strict_scored.values()) / len(strict_scored) if strict_scored else 0.0
    total_m = TOTAL.search(resp)
    usage = [p.get("usage") or {} for p in arm["prompts"]]
    in_tok = sum(u.get("input_tokens", 0) for u in usage)
    return {
        "arm": name,
        "predicted_runs": len(pred),
        "scored": len(scored),
        "accuracy": round(acc, 4),
        "accuracy_strict": round(strict_acc, 4),
        "predicted_total": int(total_m.group(1)) if total_m else None,
        "pred_pass_count": sum(pred.values()),
        "actual_total": KEY["total"],
        "input_tokens": in_tok,
    }


def main():
    rows = []
    for name in ("full", "timing", "blind", "leakfree", "small", "rag"):
        f = OUT / f"{name}.json"
        if f.exists():
            r = score_arm(name)
            if r["scored"]:
                rows.append(r)
    table = json.dumps({"actual_total": KEY["total"], "base": KEY["base"],
                        "strict_total": STRICT_TOTAL, "arms": rows}, indent=1)
    (OUT / "scores.json").write_text(table)
    for r in rows:
        print(f"{r['arm']:7s} acc={r['accuracy']:<6} strict_acc={r['accuracy_strict']:<6} scored={r['scored']:3d} "
              f"pred_total={r['predicted_total']} pred_pass={r['pred_pass_count']} in_tok={r['input_tokens']}")
    print(f"actual_total={KEY['total']} strict_total={STRICT_TOTAL} base={KEY['base']}")


if __name__ == "__main__":
    main()
