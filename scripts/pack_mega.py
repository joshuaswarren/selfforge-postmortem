#!/usr/bin/env python3
"""Arm F (mega): all four OptBench-v4 generations in ONE long-context call.

960 runs total (240 x Gen-3.2, g33, g331, g34), code + compiler output
only - the same scrubbed render as the `bands` arm: error text kept,
gate verdicts stripped, no timing. Binary correctness call per run -
a real prediction task at ~4x the context of the 240-run arms, and the
cross-generation generalization test the small arms can't show.
"""
import json
import pathlib
import os

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "packed"
DATA = pathlib.Path(os.environ.get("SF_DATA", pathlib.Path(__file__).resolve().parents[1] / "data"))
GENS = ("evalg32_v4_all.jsonl", "g33-eval-all.jsonl", "g331-eval-all.jsonl", "g34-eval-all.jsonl")
TAGS = ("g32", "g33", "g331", "g34")


def render(r, tag, idx):
    out = (r.get("reason") or "").strip()
    src = (r.get("source") or "").strip()
    if not src:
        # g331-171, g34-147/148/156: no kernel was emitted, so nothing ran.
        out = "no kernel emitted - nothing ran"
        src = "(no source emitted - generation produced no kernel)"
    elif out.lower().startswith("speedup") or not out:
        out = "ran clean (no compiler/runtime error)"
    return (
        f"--- run {tag}-{idx} ({r['task_id']} | family {r['family']} | turn {r.get('turn', 1)})\n"
        f"CODE:\n{src}\n"
        f"COMPILER/RUNTIME OUTPUT: {out}\n"
    )


def main():
    parts = []
    total = 0
    for tag, fn in zip(TAGS, GENS):
        rows = [json.loads(l) for l in (DATA / fn).open()]
        assert len(rows) == 240, f"{fn}: {len(rows)}"
        parts.append(f"=== GENERATION {tag} (240 runs) ===\n")
        parts.extend(render(r, tag, i) for i, r in enumerate(rows))
        total += len(rows)
    task = (
        "TASK: The batch above contains 960 candidate CUDA kernels from four "
        "consecutive SelfForge generations (g32, g33, g331, g34; 240 runs each, "
        "keys like 'g33-17'). For EVERY run output one line 'TAG-N: PASS' or "
        "'TAG-N: FAIL' where PASS means the kernel is numerically correct. "
        "Then one summary line per generation 'TOTAL gXX: <count of PASS>'."
    )
    prompt = ("You are grading four consecutive code-generation batches: 960 "
              "CUDA-kernel candidates total.\n\n" + "".join(parts) + "\n" + task + "\n")
    (OUT / "prompt_mega.md").write_text(prompt)
    n = len(prompt.encode())
    print(f"wrote {OUT / 'prompt_mega.md'} ({n} bytes, {total} runs)")


if __name__ == "__main__":
    main()
