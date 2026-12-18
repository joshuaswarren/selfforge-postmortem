# SelfForge postmortem: what does 240 runs of kernel-generation context actually buy?

A Contextmaxxing entry built on [SubQ Savant](https://subq.ai) (`subq-savant-1.4`).
One whole model generation — 240 CUDA-kernel candidates (15 op families x 16
runs each) from SelfForge-35B Gen-3.2 — packed into single long-context
requests. Savant predicts per-run gate outcomes and the total gate score; we
score its predictions against measured hardware results across a causal
ablation, plus a Savant-authored failure taxonomy distilled into
machine-checkable triage rules evaluated on three held-out generations.

## Contest entry: the four judging criteria

Live studio (no key, no install): <https://joshuaswarren.github.io/selfforge-postmortem/>.
How Savant is used: one live request of 122,454 input tokens holds every measured run of four
SelfForge generations (960 kernels with source, compiler output, timings), laid out family, then
task, then generation. Savant reads that lineage whole and reports the dead ends and oscillations
that repeat across generations.

| criterion | evidence in this repo | stated limit |
|---|---|---|
| Use of long context | Full lineage: 29 of 30 cross-generation cycles found, 0 false positives (F1 0.983). Same question over a 5-neighbor retrieval window of 5,265 tokens: 5 found (F1 0.278). The ladder below fills the gap between: F1 0.31 at 12.5% of the lineage, 0.41 at 25%, 0.83 at 50%, 0.85 at 75% (random order). | The pack is 122K tokens, about 3% of Savant's window. The baselines are windows of the same model, not another model. |
| Technical execution | Ground truth comes from `scripts/detect_cycles.py` with no model. CI rebuilds every chart, table and the studio page byte for byte and fails on drift. `scripts/contest_check.py` fails on a dead link, a claim that no longer matches `results/`, a gap in the studio, or a leaked key or path. All 10 synthesized kernels were compiled and run on a real GPU. | Hardware speedups are mixed per family; they are correctness-grade kernels. |
| Usefulness | `results/triage_rules.json` is a ready source-only pre-gate filter; `docs/index.html` lets a SelfForge operator browse all 960 runs and the 30 cycles. | The filter beats the majority baseline on two of three held-out generations. |
| Originality | Savant as the memory of a training loop: it holds every earlier generation's failures at once and proposes the next mutation against all of them. | One model family, one dataset. |

Media: [`docs/media/demo.mp4`](docs/media/demo.mp4) is a 36 s screen capture of the studio page, with four
screenshots beside it.

Run it without a key: `python3 scripts/contest_check.py` and open `docs/index.html`. Every live call
and its cost is in `results/spend.json`.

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

## Upgrade: the kernel-evolution studio (synthesis arms)

The passive eval above is now wrapped in an **active cross-generation synthesis loop**
(`scripts/pack_synthesis.py`, `scripts/run_synthesis.py`, `scripts/score_synthesis.py`).
All 960 runs — source, compiler diagnostics, measured outcomes, timing receipts — are
packed into ONE lineage context organized family -> task -> generation
(`packed/prompt_lineage.md`, 341,173 bytes; **122,454 input tokens measured** on the live
calls) and Savant is asked to (a) detect cross-generation oscillation/dead-end cycles and
(b) synthesize new next-generation kernel mutations that avoid every prior failure mode.
A small-context + 5-neighbor RAG baseline (5 probe tasks, latest generation + 5 labeled
neighbors, ~5K tokens) answers the identical tasks head-to-head.

**Ground truth is deterministic and model-free**: `scripts/detect_cycles.py` computes 30
cycles from `data/` alone — 3 dead families (`causal_attn`, `quantize_g64`, `rope`), 1
oscillating family (`dequantize_g64`: 5/16 -> 16/16 -> 5/16 -> 15/16 passes per generation),
2 dead lineages, 10 flapping tasks, 14 recurring failure classes.

**Detection, scored against that ground truth** (`results/synthesis.json`):

| arm | context | reported | precision | recall | F1 | F1 on the 25 RAG-reachable cycles |
|---|---:|---:|---:|---:|---:|---:|
| full-lineage Savant | 122,454 in | 29 | **1.000** | **0.967** | **0.983** | **1.000** |
| small + 5-neighbor RAG | 5,265 in | 6 | 0.833 | 0.167 | 0.278 | 0.323 |

Full-lineage caught 29/30 cycles with zero false positives (sole miss: the recurring gemm
shape-mismatch class). RAG caught 5/30 — and its one error was calling flapping task
`opt-037` a dead lineage — exactly the cross-generation blindness a 5-neighbor window has.

Disclosure: the RAG arm was sent the full arm's question, which calls its context "the COMPLETE
measured lineage of four consecutive SelfForge generations". The RAG context is one generation of
five tasks plus 25 labeled neighbors, so that sentence is wrong for it. The prompts are in
`packed/prompts_synthesis.json`. `scripts/pack_ladder.py` builds the fairer comparison: the same
question, worded as a partial window, over 12.5%, 25% and 50% of the 960 runs, chosen at random or
by BM25 rank. Results are in the next section.

## Context-size ladder: where retrieval stops being enough

Sixteen more live calls (`scripts/pack_ladder.py`, `scripts/run_ladder.py`, `scripts/score_ladder.py`;
`results/ladder.json`), each the same cycle question over a window of the lineage, scored against the
same 30 model-free cycles. A window holds the share of the 960 runs shown; "random" is a seeded random
sample of runs, "bm25" the runs a BM25 retriever ranks highest for the question.

| window | input tokens | cycles reported | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|
| 5-neighbor retrieval (the head-to-head arm) | 5,265 | 6 | 0.833 | 0.167 | 0.278 |
| random 12.5% | 16,810 | 9 | 0.667 | 0.200 | 0.308 |
| bm25 12.5% | 16,091 | 9 | 0.222 | 0.067 | 0.103 |
| random 25% | 32,238 | 14 | 0.643 | 0.300 | 0.409 |
| bm25 25% | 31,176 | 14 | 0.214 | 0.100 | 0.136 |
| random 50% | 62,199 | 28 | 0.857 | 0.800 | 0.828 |
| bm25 50% | 61,929 | 9 | 1.000 | 0.300 | 0.462 |
| random 75% | 92,254 | 29 | 0.862 | 0.833 | 0.847 |
| random (seed 2) 50% | 62,595 | 26 | 0.692 | 0.600 | 0.643 |
| random (seed 2) 75% | 92,554 | 29 | 0.724 | 0.700 | 0.712 |
| bm25 75% | 93,233 | 19 | 0.789 | 0.500 | 0.612 |
| generation g32 only (~23%) | 30,312 | 0 | — | 0.000 | 0.000 |
| generation g34 only (~27%) | 33,715 | 0 | — | 0.000 | 0.000 |
| generations g32+g34 only (~50%) | 62,558 | 3 | 1.000 | 0.100 | 0.182 |
| generations g33+g331 only (~50%) | 61,247 | 6 | 0.833 | 0.167 | 0.278 |
| full lineage, generations reversed (100%) | 122,476 | 32 | 0.906 | 0.967 | 0.935 |
| full lineage, generations reversed, run 2 (100%) | 122,476 | 30 | 0.933 | 0.933 | 0.933 |
| full lineage (100%) | 122,454 | 29 | 1.000 | 0.967 | 0.983 |

Reading it: recall climbs with the share of the lineage in the window, and the full lineage is best.
The 75% arms sharpen the shape: a random 75% window reports 29 cycles, 25 of them real, and misses
four the full lineage finds (F1 0.847 vs 0.983), while BM25 at 75% still misses half the
cycles (F1 0.612) — retrieval order, not just coverage, decides whether the pattern completes.
Two seeds on the random windows show the honest spread: seed 2 scores 0.643 at 50% and 0.712 at 75%
against seed 1's 0.828 and 0.847 — window F1 moves by roughly ±0.1 with the draw, the ordering
(75% > 50%, full >> any window) holds on both, and no window seed approaches the full lineage's 0.983.
The single-generation controls are the cleanest evidence in the table: shown only g32 or only g34 —
still ~25% of the lineage — Savant reports `TOTAL_CYCLES: 0` with zero false positives. It does not
hallucinate cross-generation structure it cannot see, and a cycle is definitionally invisible inside
one generation: the win is the cross-generation view, not the token count. The generation-pair arms
sharpen it further: g32+g34 and g33+g331 at ~50% of the lineage score F1 0.182 and 0.278 — *worse than
a random 25% window* (0.409) at twice the tokens — because only the never-pass `dead_family` and
`dead_lineage` cycles survive a skipped middle (the pair arms change which generations are visible,
not only their order, so they bound the effect rather than isolate it); every oscillation, flap and
recurring failure needs the complete ordered sequence. It is not generation count or token volume;
it is the full lineage in order. The reversed-order control now has a repeat: two reversed-order calls score F1 0.935 and 0.933 — both ~0.05 below
the chronological 0.983, each carrying 2–3 extra false positives against the chronological run's
zero. The generation labels let the model reconstruct the timeline at full coverage, and the penalty
is small but repeatable — consistent with order mattering, though the chronological arm still has
n=1.
A window of similar runs is not a substitute for the whole lineage: a cycle is a pattern across
generations, so the runs most similar to the question are not the runs that complete a pattern, and the
BM25 windows score below the random ones at every size. Limits: one call per arm, one model, two seeds on the random windows only,
and the BM25 query is mine (`packed/prompts_ladder.json`), so read the shape of the curve, not the third
decimal. The full lineage is 122K tokens in and 151K with the model's reasoning, about 4% of Savant's 4M
window, so this entry shows that the context must be large against a retrieval window, not that it
needs the whole 4M.

**Mutation synthesis** (5 target families each): full-lineage proposed 5/5 mutations that
are Python-AST-valid, free of the banned-delegation patterns (`results/triage_rules.json`),
and novel vs all 960 lineage sources; RAG also went 5/5 on the same static screen. The
measured win is detection coverage (F1 0.983 vs 0.278), not mutation validity — which is why
we then verified the mutations on real hardware (below).

**Hardware verification (real GPU, closes the PR #1 disclosure gap).** All 10 synthesized
mutations (5 full-lineage + 5 RAG) were compiled and run on a real **NVIDIA GeForce RTX 5060 Ti
(sm_120, 16 GB, NVIDIA driver 620.73.04, CUDA runtime 12.8)**, torch 2.11.0+cu128, CUDA toolkit
nvcc 13.5. Script: `scripts/hardware_verify.py`; verbatim receipt:
`results/hardware_verification.json`.

| check | result |
|---|---|
| nvcc toolchain probe (trivial kernel, `-gencode arch=compute_120,code=sm_120`, compiled AND executed) | **PASS** (`64.000000 no error`) |
| eager CUDA run numerically correct vs independent reference (allclose rtol=1e-4/atol=1e-5) | **10/10** (max abs err ≤ 9.5e-7) |
| `torch.compile` (Inductor → Triton kernels) compile pass | **10/10** |
| compiled output numerically correct | **10/10** |
| runtime (CUDA events, median of 50) vs reference, per family | see the per-family table below; shown per family only, since the references mix loop-style and fused-PyTorch baselines and a cross-family median would not be comparable |

Speedup versus the reference, median of 50 CUDA-event runs, per family (`speedup_vs_reference_by_family`
in each receipt):

| family | RTX 5060 Ti (sm_120) | GB10 (sm_121) |
|---|---:|---:|
| quantize_g64 | 4.05x | 3.95x |
| rope | 1.55x | 1.57x |
| dequantize_g64 | 1.03x | 1.03x |
| causal_attn | 0.67x | 0.11x |
| layernorm | 0.30x | 0.29x |

The mutations are plain PyTorch, so what actually ran on the GPU was PyTorch's eager kernels
and, under `torch.compile`, Inductor/Triton compiled kernels; the nvcc row verifies only that
the sm_120 CUDA toolchain itself works (it compiles and runs a trivial add kernel).

**A second GPU: NVIDIA GB10 (sm_121, 120 GiB unified memory, driver 580.178.04, torch 2.15.0+cu132).**
The same script ran the same 10 mutations: eager correct 10/10,
`torch.compile` pass 10/10 (correct 10/10),
and the nvcc probe for `compute_121` passed (`64.000000 no error`). Receipt: `results/hardware_verification_gb10.json`.
The GB10 is shared: 4 other compute processes were resident at the start, and the receipt's
`gpu_contention` block records the utilization while the script ran (mean 24.7%, max 94%, which includes this
script's own kernels). The sampler does not separate other jobs' kernels from this script's, and the GPU read 0% just before and after the run, so treat the GB10 timings as indicative. `causal_attn` is 0.11x here against 0.67x on the
5060 Ti. I measured that gap and did not investigate it. Two details of the receipt: torch's CUDA runtime is 13.2 while the installed nvcc is 13.0 (both recorded verbatim),
and the mutations are plain PyTorch, so this verifies correctness and compilation on a second architecture, not hand-tuned kernels.

Honest reading: the synthesized mutations are **numerically correct and compilable on real
hardware** — the static screen's "valid" now has a measured hardware counterpart. Speed vs the
hand-written references is mixed per family (above): these are correctness-grade kernels,
not optimized ones, and the reference for causal_attn/layernorm is PyTorch's own fused kernels.

**Interactive studio**: `docs/index.html` — a zero-dependency, GitHub-Pages-ready single
file (built byte-reproducibly by `scripts/build_studio.py`) to explore all 960 runs, the 30
cycles with caught/missed badges, family lineage, the head-to-head table, a replay of
the verbatim Savant traces, and section 06 with the real-GPU hardware-verification table.

**Spend**: every live Savant call in this repo is one row of `results/spend.json`
(`python3 scripts/spend.py`): 37 calls, 2,117,772 tokens (1,503,807 input, 334,592 of them cached, plus
613,965 output) = **$0.43 at SubQ's list price** ($0.10 / $0.01 cached / $0.50 per 1M tokens,
[release notes](https://docs.subq.ai/using-the-api/release-notes)). One ladder call's response was
lost when its job hit a time limit and was run again; the lost call is not in the ledger and cost at
most about $0.04. Savant was free to use until 2026-12-13; this repo does not claim its calls were
billed or free. `scripts/run_synthesis.py
--max-total-tokens` aborts before the $3 guard.

## Reproduce

```bash
pip install -r requirements.txt               # matplotlib for charts
python3 scripts/pack_generation.py            # packed/prompt_full.md + answer key
python3 scripts/pack_track1.py                # timing + blind + leakfree prompts
python3 scripts/pack_mega.py                  # 960-run mega prompt
python3 scripts/detect_cycles.py              # ground-truth cycles -> results/cycles.json
python3 scripts/pack_synthesis.py             # lineage pack + synthesis arms
python3 scripts/run_savant.py --arm=leakfree  # needs SUBQ key in ~/.config/subq/env
python3 scripts/run_synthesis.py              # live synthesis arms (same key handling)
python3 scripts/pack_ladder.py                # context-size ladder windows -> packed/prompts_ladder.json
python3 scripts/run_ladder.py --dry-run       # sizes and worst-case cost; --confirm-spend makes the live calls
python3 scripts/score.py                      # both rubrics -> results/scores.json
python3 scripts/score_synthesis.py            # head-to-head -> results/synthesis.json
python3 scripts/score_ladder.py               # ladder -> results/ladder.json (needs ladder calls)
python3 scripts/hardware_verify.py            # GPU compile/correctness/timing receipt (needs CUDA)
python3 scripts/apply_rules.py                # triage rules vs majority, 4 generations
python3 scripts/spend.py --write              # every live call priced -> results/spend.json
python3 scripts/make_charts.py                # docs/chart-*.svg
python3 scripts/build_studio.py               # docs/index.html (byte-reproducible)
python3 scripts/contest_check.py              # links, claims vs results/, studio, leaks
bash demo/demo.sh                             # full end-to-end walkthrough
```

`demo/demo.cast` is the recorded terminal session (asciinema v2 JSON).
`--dry-run` never writes files. Token usage of every live call is logged verbatim in
`results/*.json` and totalled in `results/spend.json`.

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
