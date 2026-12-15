#!/usr/bin/env python3
"""Pack ONE whole SelfForge-35B generation (Gen-3.2, 240 OptBench-v4 runs)
into a long-context prediction request + small/RAG baselines.

Inputs (REAL data, staged in data/ (repo-relative; override with $SF_DATA)):
  evalg32_v4_all.jsonl — 240 rows: task_id, family, source, verdict,
    reason (compiler/runtime output), speedup, timings, outcome, turn.
Withheld from the model (the answers): verdict, outcome, speedup,
  cand_median_s, bench_median_s.
Gate formula (from gate receipts): pass = verdict in (win,pass)
  OR (verdict == fail AND reason.startswith('speedup')). Gen-3.2 = 189/240.

Outputs (packed/):
  prompt_full.md  — all 240 runs (~100KB, ~26K tokens)
  prompts_small.json — 5 probe runs, no retrieval
  prompts_rag.json   — same 5 probes + 3 same-family labeled neighbors each
  answer_key.json — per-task gate booleans + totals (ground truth)
"""
import json
import os
import pathlib


HERE = pathlib.Path(__file__).resolve().parent
DATA = pathlib.Path(os.environ.get("SF_DATA", pathlib.Path(__file__).resolve().parents[1] / "data"))
OUT = HERE.parent / "packed"
OUT.mkdir(exist_ok=True)

BASE_SCORE = 174  # base model gate score (the number to beat)


def load(gen="g32"):
    name = "evalg32_v4_all.jsonl" if gen == "g32" else f"{gen}-eval-all.jsonl"
    return [json.loads(l) for l in open(DATA / name)]


def gate_pass(r):
    if r["verdict"] in ("win", "pass"):
        return True
    return r["verdict"] == "fail" and (r.get("reason") or "").startswith("speedup")


def render_row(r, idx):
    out = (r.get("reason") or "").strip() or "ran clean (no compiler/runtime error)"
    # Strip the gate's verdict text: "speedup X < required 1.5x" lines
    # leak the computed answer into the context (audit blocker 3).
    if out.lower().startswith("speedup"):
        out = "ran clean (no compiler/runtime error)"
    return (
        f"--- run {idx} ({r['task_id']} | family {r['family']} | turn {r.get('turn', 1)})\n"
        f"CODE:\n{r['source']}\n"
        f"COMPILER/RUNTIME OUTPUT: {out}\n"
    )


TASK = (
    "For EACH run above, predict whether it PASSES the gate "
    "(numerically correct AND >=1.5x speedup vs reference). "
    f"Then predict the TOTAL gate score out of 240, and list per-family pass counts. "
    f"The previous generation scored {BASE_SCORE}/240. "
    "Reply with: one line per run `task_id: PASS|FAIL`, then "
    "`TOTAL: <n>/240`, then a per-family table."
)


def main():
    g32 = load("g32")
    assert len(g32) == 240, len(g32)
    for i, r in enumerate(g32):
        r["_idx"] = i
    key = {r["_idx"]: gate_pass(r) for r in g32}
    total = sum(key.values())
    assert total == 189, total  # champion ground truth

    fam = {}
    for r in g32:
        fam.setdefault(r["family"], [0, 0])[1] += 1
        fam[r["family"]][0] += key[r["_idx"]]

    (OUT / "prompt_full.md").write_text(
        "You are grading a code-generation batch: 240 CUDA-kernel candidates "
        "(15 op families x 16 tasks) from SelfForge-35B Gen-3.2.\n\n"
        + "".join(render_row(r, r["_idx"]) for r in g32)
        + "\n" + TASK.replace("`task_id: PASS|FAIL`", "`<run #>: PASS|FAIL`") + "\n"
    )
    (OUT / "answer_key.json").write_text(json.dumps({
        "generation": "Gen-3.2", "total": total, "base": BASE_SCORE,
        "per_task": key,
        "per_family": {k: {"pass": v[0], "total": v[1]} for k, v in sorted(fam.items())},
    }, indent=1))

    # Fixed probes: 5 diverse runs by index (mixed PASS/FAIL, hidden in key)
    probes = [9, 32, 0, 55, 77]  # 2 PASS + 3 FAIL across 5 families
    pmap = {r["_idx"]: r for r in g32}
    small = [{"run": t, "render": render_row(pmap[t], t)} for t in probes]
    (OUT / "prompts_small.json").write_text(json.dumps(
        {"task": TASK, "probes": small}, indent=1))

    # RAG baseline: same probes + 3 labeled same-family neighbors from Gen-3.3
    g33 = load("g33")
    by_fam = {}
    for r in g33:
        by_fam.setdefault(r["family"], []).append(r)
    rag = []
    for t in probes:
        pr = pmap[t]
        neighbors = [x for x in by_fam[pr["family"]]][:3]
        rag.append({
            "run": t,
            "probe": render_row(pr, t),
            "retrieved": [
                {"task_id": n["task_id"],
                 "outcome": "PASS" if gate_pass(n) else "FAIL",
                 "reason": (n.get("reason") or "")[:300]} for n in neighbors
            ],
        })
    (OUT / "prompts_rag.json").write_text(json.dumps(
        {"task": TASK + " Use the retrieved labeled neighbors as your only reference.",
         "probes": rag}, indent=1))

    full_tokens = len((OUT / "prompt_full.md").read_text()) // 4
    print(f"full: 240 runs, ~{full_tokens} tokens | key total={total}")
    print(f"small: {len(small)} probes | rag: {len(rag)} probes + neighbors")


if __name__ == "__main__":
    main()
