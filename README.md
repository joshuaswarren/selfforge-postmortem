# SelfForge postmortem: what does 240 runs of kernel-generation context actually buy?

A Contextmaxxing entry built on [SubQ Savant](https://subq.ai) (`subq-savant-1.4`).
One whole model generation — 240 CUDA-kernel candidates (15 op families x 16
runs each) from SelfForge-35B Gen-3.2 — packed into single long-context
requests. Savant predicts per-run gate outcomes and the total gate score; we
score its predictions against measured hardware results across a causal
ablation, plus a Savant-authored failure taxonomy distilled into
machine-checkable triage rules evaluated on three held-out generations.

## The ablation

Six arms, one variable each (`scripts/pack_generation.py`,
`scripts/pack_track1.py`; raw eval data ships in `data/`):

| arm | context | input tokens | what it isolates |
|---|---|---:|---|
| `full` | code + compiler/runtime output, all 240 runs | 24,665 | baseline long-context read |
| `timing` | full **+ hardware timing receipts** | 31,931 | does measurable evidence change calls? |
| `leakfree` | code + errors + raw cand/bench times, **speed-verdict text stripped** | 27,850 | deterministic threshold audit from raw measurements |
| `blind` | **code only** — no compiler output, no timing | 17,639 | pure inference from source |
| `bands` | code + errors, no timing, no verdicts — asks for a **4-class speedup band** per run | 22,440 | FAIL transcribed off the error line; speed band predicted on clean runs only |
| `mega` | **all four generations in one call** — 960 runs, code + errors | 99,246 | long-context fidelity at 4x scale |
| `small` | 5 probe runs | 1,411 | context-starved baseline |
| `rag` | same 5 probes + labeled same-family neighbors | 1,726 | retrieval baseline |

Gate: numerically correct AND ≥1.5x vs the reference kernel. Two rubrics are
scored honestly: the recorded correctness gate (truth 189 = 76 wins + 113
speed-limited) and the strict asked gate (truth 76 = runs measured ≥1.5x).

## Findings

![per-run accuracy under both rubrics](docs/chart-arms.svg)

**1. Blind prediction is the headline: 0.8375 from code alone.** With no
compiler output and no timings, Savant predicted 180/240 vs the
correctness-gate truth of 189 — near-calibrated (off by 9). Correctness is
legible in source; relative speed mostly is not (0.408 strict, below the
0.683 always-FAIL baseline — predicting ≥1.5x from source is genuinely
hard). 95% Wilson CI on blind: [0.786, 0.879] (n=240); all arm CIs are in
`results/scores.json`.

**2. With raw measurements in context, Savant does exact threshold
arithmetic at scale — faithful rule application, not prediction.** The
`leakfree` arm strips the gate's speed-verdict text
("speedup X < required 1.5x") and shows raw `cand_median_s` /
`bench_median_s` receipts. Disclosure: the *correctness* verdict is
still visible in the prompt ("ran clean" vs "output mismatch"), so
strict pass reduces to 'ran clean AND bench/cand ≥ 1.5x' — a three-line
no-model parser scores the same 76/240. Savant's calls agree with that
parser on all 240 rows: deterministic threshold audit over 240 raw
records, done correctly. `blind` remains the only arm where Savant
predicts an outcome the prompt does not already encode.

**3. Timing receipts alone changed nothing — verbatim.** The `timing` arm
produced byte-identical predictions to `full`. By the time receipts arrive,
the outcome text has already decided every call.

**4. Earlier full-context runs had a label leak we now disclose.** The
original `full` prompt embedded `reason` strings containing the gate's own
verdict; Savant's calls under that prompt are transcription, not prediction
(kept committed as the `full`/`timing` results — they're the exhibit for
the mechanism finding, and the leak is why `leakfree` exists).

**5. The recorded gate and the asked gate disagree — and that reframed
everything.** An early read called Savant's 76-vs-189 "massive pessimism";
it was the rubric mismatch. Savant's own taxonomy call made the same kind
of error, counting 190/50 vs the truth 189/51.

![predicted totals vs the two truths](docs/chart-calibration.svg)

## Arm E: speedup-band prediction (the strictest honest task)

The `bands` arm is what a skeptical judge asked for: code + compiler
output only (error text visible, as a human sees it), **no timing, no
verdict text of any kind** — and instead of a binary PASS/FAIL, Savant
must call a 4-class speedup band per run: FAST (correct AND ≥1.5x), MID
(correct, 1.0-1.5x), SLOW (correct, <1.0x), FAIL (did not execute or
incorrect). The compiler text says whether a run executed; it never says
how fast. Truth: 76 FAST / 97 MID / 16 SLOW / 51 FAIL.

**Result (one live call, 22,440 input / 21,361 output tokens):** 4-class
band accuracy **0.546** — below the fair no-model baseline 0.617
("FAIL when an error is shown, else MID") — with a clean split:

- **FAIL calls: 51/51 exact.** This is transcription, not prediction:
  the error line says which runs failed; Savant reads it perfectly.
- **Speed prediction on the 189 clean runs: 0.423** — *worse* than the
  0.513 majority baseline (always-MID on clean runs). FAST precision
  **0.30**, below the FAST base rate 0.40 (predicted 47, true 76); the
  model defaults to MID for anything plausible.
- The plain result: *correctness is legible in code (given the error
  line); relative speed is not* — the same boundary the blind arm hit
  (0.8375 on the correctness rubric, 0.408 on the speed rubric) and the
  reason the label leaks mattered at all. Confusion matrix in
  `results/scores.json`.

## Arm F: 960 runs in one context (mega)

One call packs all four generations (Gen-3.2, g33, g331, g34 — 960 runs,
99,246 input / 25,874 output tokens, same scrubbed render as `bands`).
Savant returned per-run calls for all 960 plus per-generation totals.

**960/960 per-run calls match the correctness-gate truth exactly, and all
four generation totals are exact** (189 / 166 / 176 / 182). Same disclosure as `leakfree`:
"ran clean" still marks correctness in the prompt, so this measures
faithful long-context reading — but it is a hard scale result: at ~100K
input tokens, zero drift on 960 keyed rows and four arithmetic totals.
Under the strict ≥1.5x rubric the same calls score 0.862 — the known
correctness-vs-speed boundary, unchanged at scale.

Robustness disclosure: 4 of the 960 rows (g331-171, g34-147, g34-148,
g34-156) emitted **no kernel at all** — verdict and reason null, source
empty. The prompt that produced `results/mega.json` rendered these as
"ran clean" (a renderer bug; `results/mega.json`'s prompt is preserved
as `packed/prompt_mega_orig.md` for provenance). Savant still called
all 4 FAIL — from the "(no source emitted)" code line alone — the
correct call, since nothing ran. The renderer now emits "no kernel
emitted - nothing ran" for these rows (`scripts/pack_mega.py`); a
fresh pack produces the corrected `packed/prompt_mega.md`.

## Track 2: actionable output — Savant failure taxonomy + verified rules

TAX-NO-MATCH's own count was off by one — 190/50 —
an honest finding in itself.)

From the taxonomy's banned-delegation family we built a 6-pattern
prospective classifier (`scripts/apply_rules.py`, source-only, no leaked
labels) and measured it on Gen-3.2 + three held-out generations. The exportable
rule set ships as `results/triage_rules.json` (patterns + regex + per-gen
metrics) so a SelfForge triage pass can apply it directly:

| generation | source rules | majority | fail calls | McNemar vs majority |
|---|---:|---:|---:|---|
| Gen-3.2 (in-sample) | 0.808 | 0.787 | 5 | p=0.063 |
| g33 | 0.696 | 0.692 | 3 | p=1.00 (1-run margin) |
| g331 | 0.770 | 0.736 | 8 | **p=0.008** |
| g34 | 0.797 | 0.768 | 7 | **p=0.016** |

The margins are small and honestly bounded: significant on two of three
held-out generations, null on g33, in-sample on Gen-3.2. The durable value
is the taxonomy (113 near-misses = 47% of all runs, 69% of strict fails) plus a
transparent pre-gate filter — not a magic classifier. Full analysis and
limits: [docs/track2-taxonomy.md](docs/track2-taxonomy.md).

## Reproduce

```bash
pip install -r requirements.txt               # matplotlib for charts
python3 scripts/pack_generation.py            # packed/prompt_full.md + answer key
python3 scripts/pack_track1.py                # timing + blind + leakfree prompts
python3 scripts/run_savant.py --arm=leakfree  # needs SUBQ key in ~/.config/subq/env
python3 scripts/score.py                      # both rubrics -> results/scores.json
python3 scripts/apply_rules.py                # triage rules vs majority, 4 generations
python3 scripts/make_charts.py                # docs/chart-*.svg
bash demo/demo.sh                             # full end-to-end walkthrough
```

`demo/demo.cast` is the recorded terminal session (asciinema v2 JSON).
`--dry-run` never writes files. Total live spend **across all 8 live
arms and the taxonomy call**: **226,908 input + 145,241 output = 372,149 tokens. SubQ lists subq-savant-1.4 as free ($0 at list price; ≤$0.03 even at a $0.20/M-token upper bound)** —
usage logged verbatim in `results/*.json`.

## Provenance

Each `results/*.json` records `prompt_sha256` and `prompt_file` for the
exact artifact that produced it. `packed/prompt_full_labelled.md` is the
original 66,734-char labelled prompt behind `results/full.json` (the
disclosed transcription exhibit); `packed/prompt_full.md` is the scrubbed
leak-free template. `packed/prompt_code_timing.md` is also labelled
by design (it is the timing exhibit `results/timing.json` was made
from). The taxonomy call's prompt is
built in memory by `pack_taxonomy.build_prompt()`.

## Data provenance

`data/` ships the four OptBench-v4 generations used here (Gen-3.2, g33,
g331, g34): 240 runs each (15 op families x 16 runs), measured compiler
output and hardware timings, not synthetic fill. Gate score = numerically
correct runs: Gen-3.2 = 189/240 (prev gen 174). Strict "correct AND ≥1.5x"
truth = 76 runs. Full key: `packed/answer_key.json`.
