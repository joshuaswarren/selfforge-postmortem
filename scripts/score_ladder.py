#!/usr/bin/env python3
"""Score the context-size ladder against the model-free ground truth in results/cycles.json.

Reads results/ladder_<arm>.json (scripts/run_ladder.py), adds the full-lineage and 5-neighbor
retrieval arms from results/synthesis.json, and writes results/ladder.json: one row per arm with
the input tokens Savant reported and precision, recall and F1 over the 30 ground-truth cycles.
Writes nothing, and says so, when no ladder call has been made. Pure stdlib, CI-safe.
"""
import glob
import json
import pathlib

from score_synthesis import match_report, parse_cycles

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def row(arm: str, policy: str, fraction, n_runs, response: str, usage: dict, truth: list) -> dict:
    reported = parse_cycles(response or "")
    m = match_report(reported, truth)
    return {"arm": arm, "policy": policy, "fraction": fraction, "n_runs": n_runs,
            "input_tokens": (usage or {}).get("input_tokens"), "reported": len(reported),
            **{k: m[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")}}


def main() -> None:
    files = sorted(glob.glob(str(RESULTS / "ladder_*.json")))
    if not files:
        print("score_ladder: no results/ladder_*.json yet; nothing written")
        return
    truth = json.loads((RESULTS / "cycles.json").read_text())["cycles"]
    rows = []
    for path in files:
        d = json.loads(pathlib.Path(path).read_text())
        rows.append(row(d["arm"], d["policy"], d["fraction"], d["n_runs"], d["response"], d["usage"], truth))
    for arm, policy, fraction, n_runs in (("full_detect", "full", 1.0, 960), ("rag_detect", "rag5", None, 5)):
        d = json.loads((RESULTS / f"synthesis_{arm}.json").read_text())
        rows.append(row(arm, policy, fraction, n_runs, d["response"], d["usage"], truth))
    rows.sort(key=lambda r: (r["input_tokens"] or 0))
    (RESULTS / "ladder.json").write_text(json.dumps({"ground_truth_cycles": len(truth), "rows": rows}, indent=1) + "\n")

    matrix = {"cycles": [c["id"] for c in truth], "arms": {}}
    for path in files:
        d = json.loads(pathlib.Path(path).read_text())
        m = match_report(parse_cycles(d.get("response") or ""), truth)
        matrix["arms"][d["arm"]] = {
            "policy": d["policy"], "fraction": d["fraction"],
            "input_tokens": (d.get("usage") or {}).get("input_tokens"),
            "caught": sorted(mm["truth"] for mm in m["matches"] if mm["truth"]),
            "missed": sorted(m["missed"]), "fp": m["fp"],
        }
    for arm, policy, fraction, n_runs in (("full_detect", "full", 1.0, 960), ("rag_detect", "rag5", None, 5)):
        d = json.loads((RESULTS / f"synthesis_{arm}.json").read_text())
        m = match_report(parse_cycles(d.get("response") or ""), truth)
        matrix["arms"][arm] = {
            "policy": policy, "fraction": fraction,
            "input_tokens": (d.get("usage") or {}).get("input_tokens"),
            "caught": sorted(mm["truth"] for mm in m["matches"] if mm["truth"]),
            "missed": sorted(m["missed"]), "fp": m["fp"],
        }
    (RESULTS / "ladder_matrix.json").write_text(json.dumps(matrix, indent=1) + "\n")
    for r in rows:
        print(f"{r['arm']:<22} {r['input_tokens']:>8,} in  reported={r['reported']:>3}  "
              f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}")


if __name__ == "__main__":
    main()
