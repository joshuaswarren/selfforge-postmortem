#!/usr/bin/env python3
"""Score the evolutionary-synthesis arms head-to-head.

Detection: parse `CYCLE <type> <subject> :: ...` lines from
results/synthesis_{full_detect,rag_detect}.json and match them against
the deterministic ground truth in results/cycles.json
(scripts/detect_cycles.py). A reported cycle matches a ground-truth cycle
when type and subject (family / task_id) agree; for recurring_failure the
reason phrase must also word-overlap the ground-truth reason class.
Reports precision/recall/F1 overall and on the probe-reachable subset
(cycles in the five target families the RAG arm can even see).

Mutation synthesis: parse `MUTATION <family>` + python fence from
results/synthesis_{full_synth,rag_synth}.json. A mutation is VALID if it
(1) AST-parses, (2) contains no banned-delegation pattern
(results/triage_rules.json patterns + bare-@ regex), (3) is NOVEL
(normalized source differs from all 960 shipped lineage sources).
HONEST LIMIT: no CUDA toolchain exists in this environment, so "compile"
is reported as Python-AST validity + static rule screen only; hardware
compile-pass was NOT run and is not claimed.

Writes results/synthesis.json. Pure stdlib, deterministic, CI-safe
(it scores the committed live responses, never re-calls the API).
"""
import ast
import json
import pathlib
import re
import string

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data"
GENS = ("g32", "g33", "g331", "g34")
FILES = {
    "g32": "evalg32_v4_all.jsonl",
    "g33": "g33-eval-all.jsonl",
    "g331": "g331-eval-all.jsonl",
    "g34": "g34-eval-all.jsonl",
}
TARGET_FAMILIES = ("causal_attn", "rope", "quantize_g64", "dequantize_g64", "layernorm")

STOP = set("the a an of to in on the size tensor must match at did not and or is are was with for from by all any its".split())


def words(s: str) -> set:
    return {w.strip(string.punctuation).lower() for w in s.split()
            if w.strip(string.punctuation).lower() not in STOP and len(w) > 2}


def parse_cycles(text: str):
    out = []
    for line in text.splitlines():
        m = re.match(r"\s*CYCLE\s+(\w+)\s+(.+?)\s*::\s*(.*)", line)
        if m:
            out.append({"type": m.group(1), "subject": m.group(2).strip(),
                        "evidence": m.group(3).strip()})
    return out


def subject_key(cyc: dict):
    """Canonical match key: (type, family or task_id). Works for both
    reported cycles (subject string) and ground-truth cycles (family /
    task_id fields)."""
    t = cyc["type"]
    if "subject" in cyc:
        subj = cyc["subject"].strip()
    elif cyc.get("task_id"):
        subj = cyc["task_id"]
    else:
        subj = cyc.get("family", "")
    if t in ("oscillating_family", "dead_family"):
        return (t, subj.lower())
    if t in ("dead_lineage", "flapping_task"):
        m = re.search(r"(opt-\d+)", subj)
        return (t, m.group(1) if m else subj.lower())
    if t == "recurring_failure":
        fam = subj.split("|")[0].strip().lower()
        return (t, fam)
    return (t, subj.lower())


def match_report(reported, truth):
    """Greedy match reported cycles to ground-truth cycles."""
    truth_by_key = {}
    for c in truth:
        truth_by_key.setdefault(subject_key(c), []).append(c)
    used = set()
    matches = []
    for r in reported:
        key = subject_key(r)
        cand = None
        for c in truth_by_key.get(key, []):
            if id(c) in used:
                continue
            if key[0] == "recurring_failure":
                # match on cited evidence: >=2 run keys shared between the
                # reported evidence line and the ground-truth member runs
                rk = set(re.findall(r"\bg\d+-\d+\b", r.get("evidence", "")))
                tk = set(c.get("evidence", {}).get("runs", []))
                if len(rk & tk) < 2:
                    continue
            cand = c
            break
        if cand is not None:
            used.add(id(cand))
            matches.append({"reported": r, "truth": cand["id"]})
        else:
            matches.append({"reported": r, "truth": None})
    missed = [c["id"] for c in truth if id(c) not in used]
    tp = sum(1 for m in matches if m["truth"])
    fp = len(matches) - tp
    fn = len(missed)
    p = tp / (tp + fp) if tp + fp else 0.0
    r_ = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r_ / (p + r_) if p + r_ else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r_, "f1": f1,
            "matches": matches, "missed": missed}


def parse_mutations(text: str):
    out = []
    for m in re.finditer(r"MUTATION\s+(\w+)\s*```(?:python)?\s*\n(.*?)```", text, re.S):
        out.append({"family": m.group(1), "code": m.group(2).strip()})
    fixes = dict(re.findall(r"FIX\s+(\w+)\s*:\s*(.+)", text))
    return out, fixes


def norm_src(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def main() -> None:
    cycles_gt = json.loads((RESULTS / "cycles.json").read_text())
    truth = cycles_gt["cycles"]
    rules = json.loads((RESULTS / "triage_rules.json").read_text())
    banned = rules["banned_patterns"]
    bare_at = re.compile(rules["bare_matmul_regex"])

    lineage_sources = set()
    for fn in FILES.values():
        for line in (DATA / fn).open():
            lineage_sources.add(norm_src(json.loads(line).get("source")))

    detect = {}
    for arm in ("full_detect", "rag_detect"):
        d = json.loads((RESULTS / f"synthesis_{arm}.json").read_text())
        reported = parse_cycles(d.get("response") or "")
        rep = match_report(reported, truth)
        # probe-reachable subset: only cycles in the five target families
        # the RAG arm can even see; score only reported cycles in those
        # families against that subset
        sub_truth = [c for c in truth if c.get("family") in TARGET_FAMILIES]
        task_fam = {t: v["family"] for t, v in cycles_gt["task_lineage"].items()}

        def rep_family(r):
            if r["type"] in ("dead_lineage", "flapping_task"):
                m = re.search(r"(opt-\d+)", r["subject"])
                return task_fam.get(m.group(1)) if m else None
            return r["subject"].split("|")[0].strip().lower()

        sub_reported = [r for r in reported if rep_family(r) in TARGET_FAMILIES]
        sub_rep = match_report(sub_reported, sub_truth)
        detect[arm] = {
            "reported_count": len(reported),
            "usage": d.get("usage"),
            "response_kind": d.get("response_kind"),
            "overall": {k: rep[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")},
            "probe_reachable": {k: sub_rep[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")},
            "matches": rep["matches"],
            "missed": rep["missed"],
        }

    synth = {}
    for arm in ("full_synth", "rag_synth"):
        d = json.loads((RESULTS / f"synthesis_{arm}.json").read_text())
        muts, fixes = parse_mutations(d.get("response") or "")
        scored = []
        for m in muts:
            try:
                ast.parse(m["code"])
                ast_ok = True
            except SyntaxError:
                ast_ok = False
            hits = [b for b in banned if b in m["code"]]
            at_hit = bool(bare_at.search(m["code"]))
            novel = norm_src(m["code"]) not in lineage_sources
            valid = ast_ok and not hits and not at_hit and novel
            scored.append({"family": m["family"], "ast_valid": ast_ok,
                           "banned_hits": hits, "bare_at": at_hit, "novel": novel,
                           "valid": valid, "code": m["code"],
                           "fix": fixes.get(m["family"], "")})
        n_valid = sum(1 for s in scored if s["valid"])
        synth[arm] = {
            "proposed": len(scored),
            "valid": n_valid,
            "yield_rate": n_valid / len(scored) if scored else 0.0,
            "ast_valid_rate": sum(1 for s in scored if s["ast_valid"]) / len(scored) if scored else 0.0,
            "novel_rate": sum(1 for s in scored if s["novel"]) / len(scored) if scored else 0.0,
            "usage": d.get("usage"),
            "response_kind": d.get("response_kind"),
            "mutations": scored,
        }

    spend_tokens = 0
    for arm in ("full_detect", "full_synth", "rag_detect", "rag_synth"):
        d = json.loads((RESULTS / f"synthesis_{arm}.json").read_text())
        spend_tokens += (d.get("usage") or {}).get("total_tokens", 0)

    out = {
        "description": "Head-to-head: full-lineage Savant vs small-context+5-neighbor RAG. "
                       "Detection scored against deterministic ground truth "
                       "(results/cycles.json). Mutation validity = Python-AST parse + "
                       "banned-pattern screen + novelty vs all 960 lineage sources. "
                       "HONEST LIMIT: no CUDA toolchain in this environment; hardware "
                       "compile-pass was NOT measured and is not claimed.",
        "ground_truth_cycles": len(truth),
        "target_families": list(TARGET_FAMILIES),
        "detection": detect,
        "synthesis": synth,
        "spend": {
            "total_tokens_this_sprint": spend_tokens,
            "usd_at_list_price_0": 0.0,
            "usd_at_0.20_per_M_upper_bound": round(spend_tokens * 0.20 / 1_000_000, 4),
            "guard_tokens": 15_000_000,
        },
    }
    (RESULTS / "synthesis.json").write_text(json.dumps(out, indent=1))
    print(f"wrote results/synthesis.json")
    for arm, r in detect.items():
        o = r["overall"]
        print(f"detect {arm}: reported={r['reported_count']} P={o['precision']:.3f} "
              f"R={o['recall']:.3f} F1={o['f1']:.3f} (tp={o['tp']} fp={o['fp']} fn={o['fn']})")
    for arm, r in synth.items():
        print(f"synth {arm}: proposed={r['proposed']} valid={r['valid']} "
              f"yield={r['yield_rate']:.3f} ast={r['ast_valid_rate']:.3f} novel={r['novel_rate']:.3f}")
    print(f"spend: {spend_tokens} tokens total this sprint")


if __name__ == "__main__":
    main()
