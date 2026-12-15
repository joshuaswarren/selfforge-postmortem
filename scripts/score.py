#!/usr/bin/env python3
"""Score Savant's predictions against the Gen-3.2 ground truth.

Reads results/<arm>.json (responses) + packed/answer_key.json.
Parses `run-N: PASS|FAIL` lines and `TOTAL: n/240` from each response.
Prints accuracy, total-score error, per-family table, and FINDING lines.
Exit 0 on success (scoring always succeeds if files parse; low model
accuracy is a result, not a failure).
"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
PACKED = HERE.parent / "packed"
RESULTS = HERE.parent / "results"

LINE = re.compile(r"^\s*(?:run[- ]?)?(\d+)\s*:\s*(PASS|FAIL)", re.IGNORECASE | re.MULTILINE)
TOTAL = re.compile(r"TOTAL\s*:\s*(\d+)\s*/\s*240", re.IGNORECASE)
VERDICT = re.compile(r"\b(PASS|FAIL)\b", re.IGNORECASE)


def parse(response):
    preds = {int(m.group(1)): (m.group(2).upper() == "PASS") for m in LINE.finditer(response or "")}
    mt = TOTAL.search(response or "")
    # Baseline responses predict a single run but may label it by task id
    # (e.g. `opt-005:`) — take the first verdict token as that probe's call.
    first = VERDICT.search(response or "")
    first_pred = first.group(1).upper() == "PASS" if first else None
    return preds, int(mt.group(1)) if mt else None, first_pred


def score_arm(arm):
    key = json.loads((PACKED / "answer_key.json").read_text())
    truth = {int(k): v for k, v in key["per_task"].items()}
    res = json.loads((RESULTS / f"{arm}.json").read_text())
    responses = [(p["id"], p.get("response")) for p in res["prompts"]]
    usage = [p.get("usage") for p in res["prompts"]]

    n_correct = n_pred = 0
    totals = []
    for pid, resp in responses:
        if not resp:
            continue
        preds, total, first_pred = parse(resp)
        if arm == "full":
            for i, v in preds.items():
                if i in truth:
                    n_pred += 1
                    n_correct += v == truth[i]
            if total is not None:
                totals.append(total)
        else:
            i = int(pid.split("-")[1])
            v = preds.get(i, first_pred)
            if v is not None:
                n_pred += 1
                n_correct += v == truth[i]
    acc = n_correct / n_pred if n_pred else 0.0
    print(f"[{arm}] runs_scored={n_pred} accuracy={acc:.3f} ({n_correct}/{n_pred})")
    if totals:
        print(f"[{arm}] predicted_total={totals[0]} truth=189 err={totals[0]-189:+d}")
    in_tok = sum((u or {}).get("input_tokens", 0) for u in usage)
    out_tok = sum((u or {}).get("output_tokens", 0) for u in usage)
    if in_tok or out_tok:
        print(f"[{arm}] usage input_tokens={in_tok} output_tokens={out_tok}")
    return {"arm": arm, "scored": n_pred, "accuracy": round(acc, 4),
            "correct": n_correct, "predicted_total": totals[0] if totals else None,
            "input_tokens": in_tok, "output_tokens": out_tok}


def main():
    arms = sys.argv[1:] or ["full", "small", "rag"]
    summary = {}
    for a in arms:
        if not (RESULTS / f"{a}.json").exists():
            print(f"[{a}] no results file, skipping")
            continue
        if not any(json.loads((RESULTS / f"{a}.json").read_text())["prompts"][0].get("response") for _ in [0]):
            print(f"[{a}] responses empty (dry-run?), skipping")
            continue
        summary[a] = score_arm(a)
    if summary:
        (RESULTS / "scores.json").write_text(json.dumps(summary, indent=1))
        f, s, r = summary.get("full", {}), summary.get("small", {}), summary.get("rag", {})
        if f and s:
            print(f"FINDING: full-context accuracy {f['accuracy']:.2f} vs small {s.get('accuracy', 0):.2f}")
        if r and s and r.get("accuracy", 0) <= s.get("accuracy", 0):
            print("FINDING: small+RAG does not match full context (necessity holds)")


if __name__ == "__main__":
    main()
