#!/usr/bin/env python3
"""Deterministic ground-truth detector for cross-generation dead-end cycles.

Reads the four OptBench-v4 generations from data/ and computes, with no
model involved, the cycle set a perfect analyst would report:

  oscillating_family  family whose majority-pass state (>= 8 of its 16
                      runs passing in a generation) flips >= 2 times
  dead_family         family that is never majority-passing in any gen
  dead_lineage        single task (task_id) with zero passes in all 4 gens
  flapping_task       single task whose per-gen has-pass pattern flips >= 2x
  recurring_failure   (family, normalized failure reason) failing in >= 3
                      of the 4 generations

Reason normalization collapses digits so per-shape messages bucket into
one failure class. Writes results/cycles.json (cycles + per-family and
per-task lineage tables used by the web studio). Pure stdlib, CI-safe.
"""
import collections
import json
import os
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = pathlib.Path(os.environ.get("SF_DATA", ROOT / "data"))
OUT = ROOT / "results"
GENS = ("g32", "g33", "g331", "g34")
FILES = {
    "g32": "evalg32_v4_all.jsonl",
    "g33": "g33-eval-all.jsonl",
    "g331": "g331-eval-all.jsonl",
    "g34": "g34-eval-all.jsonl",
}


def norm_reason(reason: str) -> str:
    r = (reason or "").strip().lower()
    return re.sub(r"\d+", "#", r)


def flips(seq) -> int:
    return sum(1 for a, b in zip(seq, seq[1:]) if (a > 0) != (b > 0))


def main() -> None:
    data = {}
    for tag, fn in FILES.items():
        rows = [json.loads(l) for l in (DATA / fn).open()]
        assert len(rows) == 240, f"{fn}: {len(rows)} rows"
        for i, r in enumerate(rows):
            r["_key"] = f"{tag}-{i}"
        data[tag] = rows

    by_task = {g: collections.defaultdict(list) for g in GENS}
    for g in GENS:
        for r in data[g]:
            by_task[g][r["task_id"]].append(r)

    fam_tasks = collections.defaultdict(set)
    for r in data["g32"]:
        fam_tasks[r["family"]].add(r["task_id"])

    cycles = []

    # family-level per-gen pass counts; a generation counts as "passing"
    # for the family when a majority (>= 8 of 16) of its runs pass, so
    # raw-count wobble like [5,16,5,15] reads as true oscillation.
    fam_seq = {}
    fam_bin = {}
    for fam, tids in sorted(fam_tasks.items()):
        seq = []
        for g in GENS:
            seq.append(sum(1 for t in tids for r in by_task[g].get(t, [])
                           if r.get("verdict") == "pass"))
        fam_seq[fam] = seq
        fam_bin[fam] = [s >= 8 for s in seq]
        if not any(fam_bin[fam]):
            cycles.append({
                "id": f"dead_family:{fam}", "type": "dead_family", "family": fam,
                "detail": f"never majority-passing in any generation "
                          f"(passes per gen of 16: {seq})",
                "evidence": {"passes_per_gen": dict(zip(GENS, seq))},
            })
        elif flips(fam_bin[fam]) >= 2:
            cycles.append({
                "id": f"oscillating_family:{fam}", "type": "oscillating_family",
                "family": fam,
                "detail": f"majority-pass flips {flips(fam_bin[fam])}x across generations "
                          f"(passes per gen of 16: {seq})",
                "evidence": {"passes_per_gen": dict(zip(GENS, seq)),
                             "flips": flips(fam_bin[fam])},
            })

    # task-level lineage
    task_lineage = {}
    for tid in sorted(by_task["g32"]):
        fam = by_task["g32"][tid][0]["family"]
        seq = []
        for g in GENS:
            seq.append(sum(1 for r in by_task[g].get(tid, []) if r.get("verdict") == "pass"))
        task_lineage[tid] = {"family": fam, "passes_per_gen": seq,
                             "has_pass": [s > 0 for s in seq]}
        if all(s == 0 for s in seq):
            cycles.append({
                "id": f"dead_lineage:{tid}", "type": "dead_lineage", "task_id": tid,
                "family": fam,
                "detail": f"task {tid} ({fam}): 0 passes across all 4 generations (16 runs)",
                "evidence": {"passes_per_gen": dict(zip(GENS, seq))},
            })
        elif flips(seq) >= 2:
            cycles.append({
                "id": f"flapping_task:{tid}", "type": "flapping_task", "task_id": tid,
                "family": fam,
                "detail": f"task {tid} ({fam}): has-pass pattern flips {flips(seq)}x "
                          f"{[int(s > 0) for s in seq]}",
                "evidence": {"passes_per_gen": dict(zip(GENS, seq)),
                             "flips": flips(seq)},
            })

    # recurring failure modes: (family, normalized reason) failing in >= 3 gens
    fam_reason_gens = collections.defaultdict(lambda: collections.defaultdict(list))
    for g in GENS:
        for r in data[g]:
            if r.get("verdict") == "fail":
                nr = norm_reason(r.get("reason") or "")
                fam_reason_gens[(r["family"], nr)][g].append(r["_key"])
    for (fam, nr), per_gen in sorted(fam_reason_gens.items()):
        if len(per_gen) >= 3:
            total = sum(len(v) for v in per_gen.values())
            cycles.append({
                "id": f"recurring_failure:{fam}:{nr[:48]}", "type": "recurring_failure",
                "family": fam, "reason_class": nr,
                "detail": f"{fam}: failure class '{nr[:80]}' recurs in "
                          f"{len(per_gen)}/4 generations ({total} runs)",
                "evidence": {"gens": sorted(per_gen.keys()),
                             "runs_per_gen": {g: len(v) for g, v in per_gen.items()},
                             "runs": sorted(k for v in per_gen.values() for k in v)},
            })

    cycles.sort(key=lambda c: (c["type"], c["id"]))
    out = {
        "description": "Deterministic ground-truth cross-generation cycles "
                       "(computed from data/ with no model). Definitions in "
                       "scripts/detect_cycles.py docstring.",
        "generations": list(GENS),
        "cycles": cycles,
        "family_passes_per_gen": {f: dict(zip(GENS, s)) for f, s in fam_seq.items()},
        "task_lineage": task_lineage,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "cycles.json").write_text(json.dumps(out, indent=1))
    n = collections.Counter(c["type"] for c in cycles)
    print(f"wrote results/cycles.json: {len(cycles)} cycles " +
          ", ".join(f"{k}={v}" for k, v in sorted(n.items())))


if __name__ == "__main__":
    main()
