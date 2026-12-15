#!/usr/bin/env bash
# SelfForge postmortem demo: pack -> causal ablation arms -> real Savant
# output -> failure taxonomy -> triage rules. Reads only repo files
# (results/*.json hold the live responses + verbatim usage); no key needed.
set -u
cd "$(dirname "$0")/.." || exit 1

echo '$ python3 scripts/pack_generation.py && python3 scripts/pack_track1.py'
python3 scripts/pack_generation.py
python3 scripts/pack_track1.py
echo
echo '# Arms: full (code+errors) / timing / blind (code only) / leakfree (scrubbed verdicts+raw times) / bands (4-class speed prediction) / small / rag'
echo '# Live runs recorded under results/ (usage logged verbatim). To redo:'
echo '#   python3 scripts/run_savant.py --arm=all --arm=timing  (key in ~/.config/subq/env)'
echo
echo '$ python3 scripts/score.py'
python3 scripts/score.py
echo
echo '$ python3 scripts/apply_rules.py   # Savant-derived triage rules vs majority'
python3 scripts/apply_rules.py
echo
echo '$ head -c 700 results/full.json   # real Savant response (240 lines)'
python3 - <<'PY'
import json
d = json.load(open("results/full.json"))["prompts"][0]
print(d["response"][:700])
print("...")
u = d["usage"] or {}
print(f'usage: {u.get("input_tokens")} input / {u.get("output_tokens")} output tokens')
PY
echo
echo '$ python3 -c "show savant failure taxonomy counts"'
python3 - <<'PY'
import json
d = json.load(open("results/taxonomy.json"))
import re
m = re.search(r"\{.*\}", d["response"], re.S)
tax = json.loads(m.group(0)) if m else {}
for t in tax.get("taxonomy", []):
    print(f'{t["id"]:26s} n={t["count"]}')
print(f'usage: {d["usage"]["input_tokens"]} input / {d["usage"]["output_tokens"]} output tokens')
PY
