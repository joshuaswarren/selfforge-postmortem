#!/usr/bin/env python3
"""Pack the full Gen-3.2 corpus for a taxonomy request."""
import json
import os
import pathlib


ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = pathlib.Path(os.environ.get("SF_DATA", pathlib.Path(__file__).resolve().parents[1] / "data")) / "evalg32_v4_all.jsonl"
FIELDS = ("task_id", "family", "source", "reason", "verdict", "outcome")


def build_prompt():
    rows = [json.loads(line) for line in DATA.open()]
    assert len(rows) == 240, f"expected 240 runs, got {len(rows)}"
    body = "\n".join(json.dumps({k: row.get(k) for k in FIELDS}, ensure_ascii=False) for row in rows)
    prompt = ("Analyze all 240 Gen-3.2 runs below. Return compact JSON: taxonomy categories with definitions, exact counts, examples; "
              "machine-checkable source/reason rules with explicit order, prediction, coverage and correct/incorrect counts; limitations. "
              "Use gate pass=verdict win/pass, or verdict fail with reason beginning 'speedup'. Do not use task IDs or family as predictors. "
              "Distinguish gate pass/fail from infrastructure/no-forward rows. Ground counts in supplied data.\n" + body)
    return rows, prompt


def main():
    rows, prompt = build_prompt()
    print(f"packed {len(rows)} runs; {len(prompt)} chars")


if __name__ == "__main__":
    main()
