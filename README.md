# SelfForge postmortem: what does 240 runs of kernel-generation context actually buy?

A Contextmaxxing entry built on [SubQ Savant](https://subq.ai) (`subq-savant-1.4`).
One whole model generation — 240 CUDA-kernel candidates (15 op families x 16
tasks) from SelfForge-35B Gen-3.2 — packed into single long-context requests.
Savant predicts per-run gate outcomes and the total gate score; we score its
predictions against measured hardware results across **four causal-ablation
arms**, plus a Savant-authored failure taxonomy distilled into machine-checkable
triage rules evaluated on three held-out generations.

## The ablation

Five arms, one variable each (`scripts/pack_generation.py`,
`scripts/pack_track1.py`):

| arm | context | input tokens | what it isolates |
|---|---|---:|---|
| `full` | code + compiler/runtime output, all 240 runs | 24,665 | outcome text is embedded |
| `timing` | code + compiler output **+ hardware timing receipts** | 31,931 | does measurable evidence change the calls? |
| `blind` | **code only** — no compiler output, no timing | 17,639 | pure inference from source |
| `small` | 5 probe runs | 1,411 | context-starved baseline |
| `rag` | same 5 probes + 3 labeled same-family neighbors | 1,726 | retrieval baseline |

Answers withheld from every prompt; `packed/answer_key.json` holds ground truth.

## Findings

![per-run accuracy under both rubrics](docs/chart-arms.svg)

**The rubric was wrong, not the model.** The prompt asks for runs that are
"numerically correct AND >=1.5x"; the recorded gate score (189/240) counts
every numerically-correct run, including the 114 that ran below 1.5x. Under
the asked definition the truth is 76 — and Savant predicted exactly those 76
runs, in both context arms. Scored against the question it was asked:
**100% accuracy**. Scored against the other key: 0.529. The "pessimism
bias" was a scoring artifact.

**Code-only inference is real and almost calibrated.** With compiler output
stripped, Savant predicted 180/240 vs the correctness-gate truth of 189 —
0.8375 per-run accuracy, off by 9 total. It also got the *direction* of the
hard cases right (causal_attn 2/16 predicted vs 0/16 real).

**Timing receipts changed nothing — verbatim.** `timing` produced
byte-for-byte identical predictions to `full`: the same 76 PASS calls, same
TOTAL, same per-family table. By the time receipts arrive the outcome text
has already decided every call.

**The embedded outcome text is the mechanism.** `reason` lines like
`speedup 1.479x < required 1.5x` are labels in the context; long-context
reads them faithfully. Blind (no labels) is what inference actually looks
like — good at correctness (0.8375), near-chance at the 1.5x bar (0.408
strict), because relative speed is not written in the source.

![predicted totals vs the two truths](docs/chart-calibration.svg)

## Track 2: actionable output — Savant failure taxonomy + verified rules

One call distilled the corpus into a failure taxonomy
(`results/taxonomy.json`): 76 clean wins, **114 speed-limited near-misses**
(fail on <1.5x but counted in the gate score — the single biggest actionable
category: near-miss perf, not broken code), 6 banned-delegation,
13 correctness, 31 execution.

From the taxonomy's banned-delegation family we built a 6-pattern
prospective classifier (`scripts/apply_rules.py`, source-only, no leaked
labels) and measured it on Gen-3.2 + three held-out generations:

| generation | 6-pattern source rules | majority baseline | Savant full-context |
|---|---:|---:|---:|
| Gen-3.2 | **0.808** | 0.787 | 0.529* |
| g33 | **0.696** | 0.692 | — |
| g331 | **0.770** | 0.736 | — |
| g34 | **0.797** | 0.768 | — |

*vs the answer-key gate; 1.000 vs the asked gate. Full analysis:
[docs/track2-taxonomy.md](docs/track2-taxonomy.md). For pre-gate triage,
six regexes from the taxonomy beat both the majority prior and the
25K-token read — the model's durable output was the *map*, not the calls.

## Reproduce

```bash
python3 scripts/pack_generation.py          # packed/prompt_full.md + answer key
python3 scripts/pack_track1.py              # timing + blind arm prompts
python3 scripts/run_savant.py --arm=timing  # needs SUBQ key in ~/.config/subq/env
python3 scripts/score.py                    # both rubrics -> results/scores.json
python3 scripts/apply_rules.py              # triage rules vs majority, 4 generations
python3 scripts/make_charts.py              # docs/chart-*.svg
bash demo/demo.sh                           # full end-to-end walkthrough
```

`demo/demo.cast` is the recorded terminal session (asciinema v2 JSON).
Total live spend across every arm and the taxonomy call: **~110K input
tokens (~$0.011)** at $0.10/M — usage logged verbatim in `results/*.json`.

## Data provenance

The 240 runs are OptBench-v4 gate evaluations (60 held-out tasks x 4
candidates) with measured compiler output and hardware timings, not
synthetic fill. Gate score = numerically-correct runs: Gen-3.2 = 189/240
(prev gen 174). Strict "correct AND >=1.5x" truth = 76 runs. Per-family
truth (pass/16): causal_attn 0, dequantize_g64 16, gelu_tanh 15, gemm 15,
gemv 16, kv_append 14, layernorm 13, quantize_g64 8, rmsnorm 15, rope 1,
scale_add 16, silu_mul 16, softmax 13, topk8 15, vec_dot 16.
Full key: `packed/answer_key.json`.
