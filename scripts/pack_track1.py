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
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
DATA = pathlib.Path.home() / "cos877" / "data"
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


if __name__ == "__main__":
    main()
