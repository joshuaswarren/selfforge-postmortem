#!/usr/bin/env python3
"""Evaluate transparent source/reason triage rules using only Python stdlib."""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = pathlib.Path.home() / "cos877" / "data"
FILES = {"Gen-3.2": "evalg32_v4_all.jsonl", "g33": "g33-eval-all.jsonl",
         "g331": "g331-eval-all.jsonl", "g34": "g34-eval-all.jsonl"}


def gate_label(row):
    verdict, reason = row.get("verdict"), row.get("reason") or ""
    if verdict in ("win", "pass") or (verdict == "fail" and reason.startswith("speedup")):
        return True
    if verdict == "fail":
        return False
    return None


def predict(row):
    """Ordered deterministic rule: speedup fail is gate pass; explicit failure text fails; blank means pass."""
    reason = (row.get("reason") or "").strip()
    if reason.lower().startswith("speedup"):
        return True
    if reason:
        return False
    return True


# Prospective source-only rules (pre-gate: no `reason`, no timing).
# Derived from the Savant taxonomy's banned-delegation family:
# torch.cat / torch.stack / F.pad / `@`-operator matmul / .matmul().
# Everything unmatched predicts pass (the observed base rate is ~79%).
BANNED_PATTERNS = ("torch.cat", "torch.stack", "torch.pad", "F.pad",
                   ".matmul(", "torch.bmm", "torch.einsum")


def predict_source_only(row):
    src = row.get("source") or ""
    if any(p in src for p in BANNED_PATTERNS):
        return False
    # bare `a @ b` between tensors counts as a matmul delegation
    import re
    if re.search(r"[a-zA-Z_)\]]\s*@\s*[a-zA-Z_(]", src):
        return False
    return True


def metrics(labels, predictions):
    tp = sum(y and p for y, p in zip(labels, predictions))
    fp = sum((not y) and p for y, p in zip(labels, predictions))
    fn = sum(y and (not p) for y, p in zip(labels, predictions))
    tn = len(labels) - tp - fp - fn
    return {"n": len(labels), "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0, "accuracy": (tp + tn) / len(labels) if labels else 0.0,
            "true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn}


def evaluate():
    output = {"positive_class": "gate_pass", "rule": "reason startswith 'speedup' => pass; other nonempty reason => fail; empty reason => pass",
              "baseline": "majority gate class within each generation; ties predict pass", "generations": {}}
    for generation, filename in FILES.items():
        rows = [json.loads(line) for line in (DATA / filename).open()]
        known = [(gate_label(r), predict(r)) for r in rows if gate_label(r) is not None]
        labels, preds = [x[0] for x in known], [x[1] for x in known]
        positives = sum(labels)
        majority = positives >= len(labels) - positives
        source_preds = [predict_source_only(r) for r in rows if gate_label(r) is not None]
        output["generations"][generation] = {"rows": len(rows), "excluded_unknown_labels": len(rows) - len(labels),
            "rules": metrics(labels, preds), "majority_baseline": metrics(labels, [majority] * len(labels)),
            "source_only_rules": metrics(labels, source_preds),
            "gate_passes": positives, "gate_fails": len(labels) - positives}
    return output


def main():
    result = evaluate()
    (ROOT / "results" / "rules_eval.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{'generation':<12} {'method':<18} {'precision':>10} {'recall':>10} {'accuracy':>10}")
    for gen, methods in result["generations"].items():
        for name, m in (("rules", methods["rules"]), ("source_only", methods["source_only_rules"]), ("majority", methods["majority_baseline"])):
            print(f"{gen:<12} {name:<18} {m['precision']:>10.3f} {m['recall']:>10.3f} {m['accuracy']:>10.3f}")


if __name__ == "__main__":
    main()
