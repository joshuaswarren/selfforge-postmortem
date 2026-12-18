#!/usr/bin/env python3
"""Pack the evolutionary-synthesis arms.

Builds ONE giant lineage context from all four generations (960 runs:
source + compiler/runtime diagnostics + measured outcome + timing
receipts), organized family -> task -> generation so cross-generation
lineages are visible in a single read:

  packed/prompt_lineage.md        the shared ~100K+-token context
  packed/prompts_synthesis.json   four arms:
    full_detect / full_synth      lineage context + detection / mutation task
    rag_detect  / rag_synth       small-context baseline: 5 probe tasks
                                  (one per target family) showing only the
                                  latest generation's runs + 5 labeled
                                  same-family retrieved neighbors - the
                                  repo's 5-neighbor RAG regime, which by
                                  construction cannot see cross-generation
                                  oscillation.

Target families for mutation synthesis: the dead / oscillating / weak
families - causal_attn, rope, quantize_g64, dequantize_g64, layernorm.

This is a diagnostic task over MEASURED outcomes (verdicts/reasons are
real hardware results shipped in data/), not a hidden-label prediction;
that is disclosed in the prompts and README. Pure stdlib, CI-safe.
"""
import collections
import json
import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = pathlib.Path(os.environ.get("SF_DATA", ROOT / "data"))
OUT = ROOT / "packed"
GENS = ("g32", "g33", "g331", "g34")
FILES = {
    "g32": "evalg32_v4_all.jsonl",
    "g33": "g33-eval-all.jsonl",
    "g331": "g331-eval-all.jsonl",
    "g34": "g34-eval-all.jsonl",
}
TARGET_FAMILIES = ("causal_attn", "rope", "quantize_g64", "dequantize_g64", "layernorm")
# one probe task per target family (dead lineage / flapping picks)
PROBE_TASKS = {
    "causal_attn": "opt-003",
    "rope": "opt-037",
    "quantize_g64": "opt-032",
    "dequantize_g64": "opt-008",
    "layernorm": "opt-025",
}
BANNED = ("torch.cat", "torch.stack", "torch.pad", "F.pad", ".matmul(",
          "torch.bmm", "torch.einsum", "bare @ matmul")

DETECT_TASK = """TASK A - CROSS-GENERATION DEAD-END CYCLE DETECTION.
The context above is the COMPLETE measured lineage of four consecutive
SelfForge generations (960 runs, keys 'gXX-N'). Using ONLY what is in
this context, detect cross-generation oscillation and dead-end cycles
that a per-run or 5-neighbor view cannot see. Report each cycle on one
line, exactly:

CYCLE <type> <subject> :: <one-line evidence with generation keys>

where <type> is one of: oscillating_family (family whose majority-pass
state flips >=2x across generations), dead_family (never majority-passing
in any generation), dead_lineage (one task_id with zero passes in all 4
generations), flapping_task (one task_id whose has-pass pattern flips
>=2x), recurring_failure (family + failure-reason class failing in >=3
of 4 generations). <subject> is the family name, or task_id, or
'family | reason-class'. Then one final line: TOTAL_CYCLES: <n>.
Do not invent cycles that are not supported by the lineage above."""

SYNTH_TASK = """TASK B - NEXT-GENERATION KERNEL MUTATION SYNTHESIS.
Using the COMPLETE four-generation lineage above, synthesize concrete
NEW next-generation kernel mutations for these five target families:
causal_attn, rope, quantize_g64, dequantize_g64, layernorm.

For EACH target family output exactly one block:

MUTATION <family>
```python
<complete, self-contained `def forward(...)` kernel implementation>
```
FIX <family>: <one-line curriculum/instruction fix for the generator>

Hard constraints (all prior failure modes are visible in the lineage):
- no banned delegation: """ + ", ".join(BANNED) + """
- avoid repeating the family's recurring failure classes (shape
  mismatches, uniform/extremes output mismatch, masked_fill/triu type
  errors, banned-op delegation, char-vs-float dtype errors)
- the mutation must be NEW: do not copy any run already in the lineage.
Output all five MUTATION blocks, then all five FIX lines."""


def load():
    data = {}
    for tag, fn in FILES.items():
        rows = [json.loads(l) for l in (DATA / fn).open()]
        assert len(rows) == 240, f"{fn}: {len(rows)}"
        for i, r in enumerate(rows):
            r["_key"] = f"{tag}-{i}"
        data[tag] = rows
    return data


def render_run(r):
    src = (r.get("source") or "").strip() or "(no source emitted - generation produced no kernel)"
    out = (r.get("reason") or "").strip() or "ran clean (no compiler/runtime error)"
    verdict = r.get("verdict") or "none"
    timing = ""
    if isinstance(r.get("speedup"), (int, float)):
        timing = f" | measured speedup {r['speedup']}x"
    elif r.get("cand_median_s") is not None and r.get("bench_median_s"):
        timing = f" | cand {r['cand_median_s']}s vs bench {r['bench_median_s']}s"
    return (f"--- run {r['_key']} ({r['task_id']} | family {r['family']})\n"
            f"MEASURED OUTCOME: {verdict}{timing}\n"
            f"CODE:\n{src}\n"
            f"COMPILER/RUNTIME OUTPUT: {out}\n")


def build_lineage_pack(data, keep=None, gens=None):
    """The whole lineage, or with `keep` (a set of run keys) only a window of it. A window is laid out
    the same way; empty families, tasks and generations are left out and the heading says how many of
    the 960 runs it holds."""
    gens = tuple(gens) if gens else GENS
    by_fam = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for g in gens:
        for r in data[g]:
            if keep is None or r["_key"] in keep:
                by_fam[r["family"]][r["task_id"]][g].append(r)
    if keep is None:
        heading = "SELFFORGE KERNEL-EVOLUTION LINEAGE - 4 GENERATIONS x 240 RUNS = 960 MEASURED RUNS.\n"
    else:
        heading = (f"SELFFORGE KERNEL-EVOLUTION LINEAGE WINDOW - {len(keep)} OF THE 960 MEASURED RUNS "
                   "(4 GENERATIONS x 240 RUNS). The other runs are not shown.\n")
    parts = [heading +
             "Organized by op family -> task -> generation. MEASURED OUTCOME is the real\n"
             "hardware gate result (pass/fail + timing receipt); COMPILER/RUNTIME OUTPUT is\n"
             "the real diagnostic text. Nothing below is synthetic.\n"]
    for fam in sorted(by_fam):
        parts.append(f"\n===== FAMILY {fam} =====\n")
        for tid in sorted(by_fam[fam]):
            parts.append(f"\n--- TASK {tid} ({fam}) ---\n")
            for g in gens:
                if keep is not None and not by_fam[fam][tid][g]:
                    continue
                parts.append(f"  [{g}]\n")
                for r in sorted(by_fam[fam][tid][g], key=lambda r: r["_key"]):
                    parts.append("  " + render_run(r).replace("\n", "\n  "))
    return "\n".join(parts)


def build_rag_probes(data):
    """Small-context + 5-neighbor RAG baseline: per target family, one
    probe task shown with ONLY its latest-generation (g34) runs plus 5
    labeled same-family neighbors retrieved from earlier generations."""
    by_task = {g: collections.defaultdict(list) for g in GENS}
    for g in GENS:
        for r in data[g]:
            by_task[g][r["task_id"]].append(r)
    probes = []
    for fam, tid in PROBE_TASKS.items():
        probe_runs = sorted(by_task["g34"].get(tid, []), key=lambda r: r["_key"])
        probe = "".join(render_run(r) for r in probe_runs)
        # 5 labeled neighbors: same family, earliest generations first
        neighbors = []
        for g in ("g32", "g33", "g331"):
            for r in sorted(by_task[g].get(tid, []), key=lambda r: r["_key"]):
                if r["family"] != fam:
                    continue
                if len(neighbors) >= 5:
                    break
                outcome = r.get("verdict") or "none"
                reason = (r.get("reason") or "").strip()[:120]
                neighbors.append({"key": r["_key"], "task_id": r["task_id"],
                                  "outcome": outcome, "reason": reason})
            if len(neighbors) >= 5:
                break
        probes.append({"family": fam, "task_id": tid, "probe": probe,
                       "retrieved": neighbors})
    return probes


def main():
    data = load()
    pack = build_lineage_pack(data)
    (OUT / "prompt_lineage.md").write_text(pack)
    n_bytes = len(pack.encode())
    est_tokens = max(1, n_bytes // 4)

    probes = build_rag_probes(data)
    rag_context = (
        "You are analyzing the LATEST SelfForge generation (g34) for five probe\n"
        "tasks, one per target family, plus 5 retrieved labeled same-family\n"
        "neighbors per probe. This is all the context you get.\n\n"
        + "\n\n".join(
            f"=== PROBE {p['family']} | task {p['task_id']} (latest generation only) ===\n"
            f"{p['probe']}\nRETRIEVED NEIGHBORS:\n"
            + "\n".join(f"[retrieved {n['key']} {n['task_id']} -> {n['outcome']}] {n['reason']}"
                        for n in p["retrieved"])
            for p in probes)
    )

    arms = {
        "model": "subq-savant-1.4",
        "lineage_context_file": "packed/prompt_lineage.md",
        "lineage_context_bytes": n_bytes,
        "lineage_est_tokens": est_tokens,
        "target_families": list(TARGET_FAMILIES),
        "banned_ops": list(BANNED),
        "arms": {
            "full_detect": {"context": "@lineage", "question": DETECT_TASK,
                            "max_output_tokens": 60000},
            "full_synth": {"context": "@lineage", "question": SYNTH_TASK,
                           "max_output_tokens": 60000},
            "rag_detect": {"context": rag_context, "question": DETECT_TASK,
                           "max_output_tokens": 20000},
            "rag_synth": {"context": rag_context, "question": SYNTH_TASK,
                          "max_output_tokens": 24000},
        },
    }
    (OUT / "prompts_synthesis.json").write_text(json.dumps(arms, indent=1))
    print(f"wrote packed/prompt_lineage.md ({n_bytes} bytes, ~{est_tokens} tokens, 960 runs)")
    print(f"wrote packed/prompts_synthesis.json (4 arms; rag context "
          f"{len(rag_context)} chars, ~{max(1, len(rag_context)//4)} tokens)")


if __name__ == "__main__":
    main()
