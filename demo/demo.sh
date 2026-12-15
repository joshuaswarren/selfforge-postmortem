#!/usr/bin/env bash
# SelfForge postmortem demo: pack -> run (live if SUBQ key present, dry-run
# otherwise) -> score. No secrets printed; key is read only from
# ~/.config/subq/env by run_savant.py and never echoed.
set -u
cd "$(dirname "$0")/.." || exit 1

echo '$ python3 scripts/pack_generation.py'
python3 scripts/pack_generation.py
echo
echo '$ ls packed/'
ls packed/
echo
if [ -f "$HOME/.config/subq/env" ]; then
  echo '$ python3 scripts/run_savant.py --arm=all   # LIVE: key present'
  python3 scripts/run_savant.py --arm=all
  echo
  echo '$ python3 scripts/score.py'
  python3 scripts/score.py
else
  echo '$ python3 scripts/run_savant.py --dry-run --arm=all   # SUBQ-KEY-WAITING'
  python3 scripts/run_savant.py --dry-run --arm=all
  echo
  echo '(live model output + scores land here once the key is provisioned)'
fi
