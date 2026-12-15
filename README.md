# SelfForge postmortem: does a 240-run GPU-kernel generation fit in one context?

A Contextmaxxing entry built on [SubQ Savant](https://subq.ai) (`subq-savant-1.4`).
One whole model generation — 240 CUDA-kernel candidates (15 op families x 16
tasks) from SelfForge-35B Gen-3.2 — packed into a single long-context request.
Savant predicts per-run gate outcomes and the total gate score; we score its
predictions against the measured hardware results, and run small-context and
small+RAG baselines to test whether full context was actually necessary.

## How it uses Savant

`scripts/pack_generation.py` builds three arms from the same 240 measured runs:

- **full** — all 240 runs (code + compiler/runtime output, ~16.7K tokens) in one
  `v1/chat/completions` call to `subq-savant-1.4`; model returns per-run
  `PASS|FAIL` plus `TOTAL: n/240` and a per-family table.
- **small** — 5 probe runs only (~0.8K tokens), same question.
- **rag** — the same 5 probes plus 3 labeled same-family neighbors each
  (~1.2K tokens), simulating retrieval of similar past runs.

`scripts/run_savant.py` sends the arms (key read only from
`~/.config/subq/env`, never printed or committed) and logs `usage` verbatim.
`scripts/score.py` parses responses and scores them against
`packed/answer_key.json` (gate: numerically correct AND >=1.5x speedup;
Gen-3.2 truth = 189/240).

## Findings

- Full-context arm: _pending live run — see `results/`._
- Baseline arms (5 probes): _pending live run._
- Verdict under test: the full 240-run context should beat both baselines;
  that gap is the entry's long-context claim (contest rule 7, first tiebreaker).

## Reproduce

```bash
python3 scripts/pack_generation.py        # packed/*.md + answer_key.json
python3 scripts/run_savant.py --arm=all   # needs SUBQ key in ~/.config/subq/env
python3 scripts/score.py                  # results/scores.json + FINDING lines
bash demo/demo.sh                         # end-to-end terminal demo
```

`demo/demo.cast` is the recorded terminal session (asciinema v2, no player
needed to inspect — it's JSON lines). Total input for all three arms is under
20K tokens.

## Data provenance

The 240 runs are OptBench-v4 gate evaluations (60 held-out tasks x 4
candidates) with measured compiler output and hardware timings, not synthetic
fill. Per-family truth (pass/16): causal_attn 0, dequantize_g64 16, gelu_tanh 15,
gemm 15, gemv 16, kv_append 14, layernorm 13, quantize_g64 8, rmsnorm 15,
rope 1, scale_add 16, silu_mul 16, softmax 13, topk8 15, vec_dot 16.
Previous generation scored 174/240; Gen-3.2 scored 189/240 (promotion).
Full table: `packed/answer_key.json`.
