#!/usr/bin/env bash
# SelfForge postmortem demo: pack -> score the recorded live run -> show the
# real Savant output. Reads only files in the repo (results/*.json hold the
# live responses + verbatim usage); no key needed, no secrets printed.
set -u
cd "$(dirname "$0")/.." || exit 1

echo '$ python3 scripts/pack_generation.py'
python3 scripts/pack_generation.py
echo
echo '$ ls packed/'
ls packed/
echo
echo '# Live run already recorded under results/ (usage logged verbatim).'
echo '# To reproduce it: SUBQ key in ~/.config/subq/env (chmod 600), then'
echo '#   python3 scripts/run_savant.py --arm=all'
echo
echo '$ python3 scripts/score.py'
python3 scripts/score.py
echo
echo '$ head -c 900 results/full.json   # the real Savant response (240 lines)'
python3 - <<'PY'
import json
d = json.load(open("results/full.json"))["prompts"][0]
print(d["response"][:900])
print("...")
u = d["usage"]
print(f'usage: {u["input_tokens"]} input tokens, {u["output_tokens"]} output tokens')
PY
