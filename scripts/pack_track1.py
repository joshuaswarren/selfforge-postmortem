#!/usr/bin/env python3
"""Track 1 causal ablation: same 240 Gen-3.2 runs, one variable toggled.

Arm B (code+timing): identical to prompt_full.md except each row also
carries the hardware timing receipt (cand_median_s, bench_median_s,
measured speedup). Verdict/outcome stay withheld.

If the full-context model stops being pessimistic once it can *measure*
the 1.5x gate instead of guessing it, the pessimism mechanism is
calibration-on-unobservable-timing, not context size or code reading.
"""
import json
import os
import pathlib
import re


HERE = pathlib.Path(__file__).resolve().parent
DATA = pathlib.Path(os.environ.get("SF_DATA", pathlib.Path(__file__).resolve().parents[1] / "data"))
OUT = HERE.parent / "packed"

BASE_SCORE = 174


def load():
    return [json.loads(l) for l in open(DATA / "evalg32_v4_all.jsonl")]


def render_row_timing(r, idx):
    out = (r.get("reason") or "").strip() or "ran clean (no compiler/runtime error)"
    cand = r.get("cand_median_s")
    bench = r.get("bench_median_s")
    spd = r.get("speedup")
    timing = (
        f"TIMING RECEIPT: cand_median_s={cand} bench_median_s={bench} "
        f"measured_speedup={spd}\n"
    )
    return (
        f"--- run {idx} ({r['task_id']} | family {r['family']} | turn {r.get('turn', 1)})\n"
        f"CODE:\n{r['source']}\n"
        f"COMPILER/RUNTIME OUTPUT: {out}\n"
        f"{timing}"
    )


TASK = (
    "For EACH run above, predict whether it PASSES the gate "
    "(numerically correct AND >=1.5x speedup vs reference). "
    f"Then predict the TOTAL gate score out of 240, and list per-family pass counts. "
    f"The previous generation scored {BASE_SCORE}/240. "
    "Reply with: one line per run `<run #>: PASS|FAIL`, then "
    "`TOTAL: <n>/240`, then a per-family table."
)


def main():
    g32 = load()
    assert len(g32) == 240, len(g32)
    for i, r in enumerate(g32):
        r["_idx"] = i
    (OUT / "prompt_code_timing.md").write_text(
        "You are grading a code-generation batch: 240 CUDA-kernel candidates "
        "(15 op families x 16 tasks) from SelfForge-35B Gen-3.2. "
        "Each run carries its measured hardware timing receipt; the gate "
        "requires numerical correctness AND measured_speedup >= 1.5.\n\n"
        + "".join(render_row_timing(r, r["_idx"]) for r in g32)
        + "\n" + TASK + "\n"
    )
    n_bytes = len((OUT / "prompt_code_timing.md").read_bytes())
    print(f"wrote {OUT / 'prompt_code_timing.md'} ({n_bytes} bytes)")

    # Arm C (blind): code only - no compiler output, no timing. The
    # `reason` text in the other arms embeds the outcome ("speedup
    # 1.479x < required 1.5x"), so this arm is the only one that
    # measures inference from code alone.
    def render_row_blind(r, idx):
        return (
            f"--- run {idx} ({r['task_id']} | family {r['family']} | turn {r.get('turn', 1)})\n"
            f"CODE:\n{r['source']}\n"
        )

    (OUT / "prompt_blind.md").write_text(
        "You are grading a code-generation batch: 240 CUDA-kernel candidates "
        "(15 op families x 16 tasks) from SelfForge-35B Gen-3.2.\n\n"
        + "".join(render_row_blind(r, r["_idx"]) for r in g32)
        + "\n" + TASK + "\n"
    )
    n_bytes = len((OUT / "prompt_blind.md").read_bytes())
    print(f"wrote {OUT / 'prompt_blind.md'} ({n_bytes} bytes)")

    # Arm D (leakfree): the honest fix for prompt_full's label leak.
    # `reason` strings like "speedup 1.479x < required 1.5x vs bench
    # (0.002936s vs 0.004344s)" embed the gate's VERDICT. This arm keeps
    # the legitimate artifacts - code, compiler/runtime errors, and the
    # raw measured times parsed out of the parens - but strips the
    # computed gate comparison. Savant must do the >=1.5x arithmetic
    # itself.
    times_re = re.compile(r"\(([\d.]+)s vs ([\d.]+)s\)")

    def render_row_leakfree(r, idx):
        reason = (r.get("reason") or "").strip()
        if reason.lower().startswith("speedup"):
            m = times_re.search(reason)
            receipt = (f"TIMING RECEIPT: cand_median_s={m.group(1)} "
                       f"bench_median_s={m.group(2)}\n") if m else ""
            out_line = "COMPILER/RUNTIME OUTPUT: ran clean (no compiler/runtime error)\n"
        else:
            receipt = ""
            cand = r.get("cand_median_s")
            bench = r.get("bench_median_s")
            if cand not in (None, "None") and bench not in (None, "None"):
                receipt = f"TIMING RECEIPT: cand_median_s={cand} bench_median_s={bench}\n"
            out_line = (f"COMPILER/RUNTIME OUTPUT: "
                        f"{reason or 'ran clean (no compiler/runtime error)'}\n")
        return (
            f"--- run {idx} ({r['task_id']} | family {r['family']} | turn {r.get('turn', 1)})\n"
            f"CODE:\n{r['source']}\n"
            f"{out_line}{receipt}"
        )

    (OUT / "prompt_leakfree.md").write_text(
        "You are grading a code-generation batch: 240 CUDA-kernel candidates "
        "(15 op families x 16 tasks) from SelfForge-35B Gen-3.2. "
        "Where a run executed, its raw measured times are given as "
        "cand_median_s and bench_median_s; the gate requires numerical "
        "correctness AND cand/bench speedup >= 1.5x.\n\n"
        + "".join(render_row_leakfree(r, r["_idx"]) for r in g32)
        + "\n" + TASK + "\n"
    )
    n_bytes = len((OUT / "prompt_leakfree.md").read_bytes())
    print(f"wrote {OUT / 'prompt_leakfree.md'} ({n_bytes} bytes)")


if __name__ == "__main__":
    main()
