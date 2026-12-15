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

# Band truth (FAST/MID/SLOW/FAIL) from measured evidence:
#   real speedup field, else the (cand vs bench) parens embedded in the
#   speedup-fail reason text, else FAIL (no measured run / incorrect).
_TIMES = re.compile(r"\(([\d.]+)s vs ([\d.]+)s\)")


def _band(r):
    s = r.get("speedup")
    if not isinstance(s, (int, float)):
        m = _TIMES.search(r.get("reason") or "")
        if m:
            s = float(m.group(2)) / float(m.group(1))
    if not isinstance(s, (int, float)):
        return "FAIL"
    return "FAST" if s >= 1.5 else "MID" if s >= 1.0 else "SLOW"


BANDS = {i: _band(r) for i, r in enumerate(ROWS)}
BAND_TOTALS = {b: sum(1 for v in BANDS.values() if v == b)
               for b in ("FAST", "MID", "SLOW", "FAIL")}
BAND_LINE = re.compile(
    r"(?:run\s+)?(?:#|opt-)?(\d{1,3})\s*[:.)-]\s*(FAST|MID|SLOW|FAIL)\b", re.I)

# --- mega arm: 4 generations x 240, keys 'gXX-N' -----------------------------
GEN_FILES = {"g32": "evalg32_v4_all.jsonl", "g33": "g33-eval-all.jsonl",
             "g331": "g331-eval-all.jsonl", "g34": "g34-eval-all.jsonl"}
MEGA_LINE = re.compile(
    r"\b(g331|g34|g33|g32)-(\d{1,3})\s*[:.)-]\s*(PASS|FAIL)\b", re.I)
MEGA_TOTAL = re.compile(r"TOTAL\s+(g331|g34|g33|g32)\s*[:=]?\s*(\d{1,3})", re.I)


def mega_truth():
    # gate convention: win/pass OR a speedup-fail (numerically correct but
    # under the 1.5x bar) counts as a correct run - same label as apply_rules.
    truth = {}
    strict = {}
    for tag, fn in GEN_FILES.items():
        for i, l in enumerate((DATA / fn).open()):
            r = json.loads(l)
            v = r.get("verdict") in ("win", "pass") or \
                (r.get("reason") or "").startswith("speedup")
            truth[(tag, i)] = v
            strict[(tag, i)] = _band(r) == "FAST"
    return truth, strict


def score_mega(name: str) -> dict:
    arm = json.loads((OUT / f"{name}.json").read_text())
    resp = "\n".join(p["response"] or "" for p in arm["prompts"])
    truth, strict_t = mega_truth()
    pred = {}
    for m in MEGA_LINE.finditer(resp):
        idx = int(m.group(2))
        if idx <= 239:
            pred[(m.group(1), idx)] = m.group(3).upper() == "PASS"
    per_gen = {}
    for tag in GEN_FILES:
        scored = [(truth[(tag, i)], pred[(tag, i)]) for i in range(240)
                  if (tag, i) in pred]
        if scored:
            acc = sum(t == p for t, p in scored) / len(scored)
            per_gen[tag] = {"n": len(scored), "accuracy": round(acc, 4),
                            "truth_pass": sum(t for t, _ in scored),
                            "pred_pass": sum(p for _, p in scored)}
    all_sc = [(truth[k], v) for k, v in pred.items() if k in truth]
    strict_sc = [(strict_t[k], v) for k, v in pred.items() if k in strict_t]
    usage = [p.get("usage") or {} for p in arm["prompts"]]
    totals = {m.group(1): int(m.group(2)) for m in MEGA_TOTAL.finditer(resp)}
    return {
        "arm": name,
        "predicted_runs": len(pred),
        "scored": len(all_sc),
        "accuracy": round(sum(t == p for t, p in all_sc) / len(all_sc), 4) if all_sc else 0.0,
        "accuracy_strict": round(sum(t == p for t, p in strict_sc) / len(strict_sc), 4) if strict_sc else 0.0,
        "per_generation": per_gen,
        "model_totals": totals,
        "pred_pass_count": sum(pred.values()),
        "predicted_total": None,
        "input_tokens": sum(u.get("input_tokens", 0) for u in usage),
    }


def band_predictions(text: str) -> dict[int, str]:
    out = {}
    for m in BAND_LINE.finditer(text):
        idx = int(m.group(1))
        if idx <= 240:
            out[idx] = m.group(2).upper()
    return out


def score_bands(name: str) -> dict:
    arm = json.loads((OUT / f"{name}.json").read_text())
    resp = "\n".join(p["response"] or "" for p in arm["prompts"])
    pred = band_predictions(resp)
    confusion = {}
    correct = 0
    for i, p in pred.items():
        t = BANDS[i]
        confusion[f"{t}->{p}"] = confusion.get(f"{t}->{p}", 0) + 1
        correct += p == t
    # FAST is the strict-gate positive class
    tp = sum(1 for i, p in pred.items() if p == "FAST" and BANDS[i] == "FAST")
    fp = sum(1 for i, p in pred.items() if p == "FAST" and BANDS[i] != "FAST")
    fn = sum(1 for i, p in pred.items() if p != "FAST" and BANDS[i] == "FAST")
    fast_calls = tp + fp
    # The predictive subset: the 189 clean runs (FAIL rows are read off the
    # error line, not predicted).
    clean = [i for i in range(240) if BANDS[i] != "FAIL"]
    clean_correct = sum(1 for i in clean if pred.get(i) == BANDS[i])
    clean_majority = max(
        sum(1 for i in clean if BANDS[i] == b) for b in ("FAST", "MID", "SLOW"))
    usage = [p.get("usage") or {} for p in arm["prompts"]]
    return {
        "arm": name,
        "predicted_runs": len(pred),
        "scored": len(pred),
        "band_accuracy": round(correct / len(pred), 4) if pred else 0.0,
        "band_accuracy_clean": round(clean_correct / len(clean), 4),
        "band_majority_clean": round(clean_majority / len(clean), 4),
        "band_confusion": confusion,
        "band_truth": BAND_TOTALS,
        "fast_precision": round(tp / fast_calls, 4) if fast_calls else 0.0,
        "fast_base_clean": round(
            sum(1 for i in clean if BANDS[i] == "FAST") / len(clean), 4),
        "fast_recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
        "accuracy": None,
        "accuracy_strict": None,
        "pred_pass_count": fast_calls,
        "predicted_total": fast_calls,
        "input_tokens": sum(u.get("input_tokens", 0) for u in usage),
    }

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


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95%)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / d
    return (round(c - half, 4), round(c + half, 4))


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
    k = sum(scored.values())
    ks = sum(strict_scored.values())
    total_m = TOTAL.search(resp)
    usage = [p.get("usage") or {} for p in arm["prompts"]]
    in_tok = sum(u.get("input_tokens", 0) for u in usage)
    return {
        "arm": name,
        "predicted_runs": len(pred),
        "scored": len(scored),
        "accuracy": round(acc, 4),
        "accuracy_ci95": list(wilson(k, len(scored))),
        "accuracy_strict": round(strict_acc, 4),
        "accuracy_strict_ci95": list(wilson(ks, len(strict_scored))),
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
    bf = OUT / "bands.json"
    if bf.exists():
        rb = score_bands("bands")
        if rb["scored"]:
            rows.append(rb)
    mf = OUT / "mega.json"
    if mf.exists():
        rm = score_mega("mega")
        if rm["scored"]:
            rows.append(rm)
    table = json.dumps({"actual_total": KEY["total"], "base": KEY["base"],
                        "strict_total": STRICT_TOTAL, "arms": rows}, indent=1)
    (OUT / "scores.json").write_text(table)
    for r in rows:
        if r['arm'] == 'mega':
            print(f"{r['arm']:7s} acc={r['accuracy']:<6} scored={r['scored']:3d} per-gen={r['per_generation']} in_tok={r['input_tokens']}")
        elif r['arm'] == 'bands':
            print(f"{r['arm']:7s} band_acc={r['band_accuracy']:<6} scored={r['scored']:3d} "
                  f"fastP={r['fast_precision']} fastR={r['fast_recall']} in_tok={r['input_tokens']}")
            print('        truth:', r['band_truth'], '| confusion:', r['band_confusion'])
        else:
            print(f"{r['arm']:7s} acc={r['accuracy']:<6} strict_acc={r['accuracy_strict']:<6} scored={r['scored']:3d} "
                  f"pred_total={r['predicted_total']} pred_pass={r['pred_pass_count']} in_tok={r['input_tokens']}")
    print(f"actual_total={KEY['total']} strict_total={STRICT_TOTAL} base={KEY['base']}")


if __name__ == "__main__":
    main()
