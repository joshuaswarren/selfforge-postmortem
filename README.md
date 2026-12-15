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

Full run: 24,665 input tokens, one request, all 240 runs → per-run accuracy
**0.529** and predicted `TOTAL: 76/240` vs the real 189 (off by 113).
Baselines: small 3/5, small+RAG 4/5 on per-probe calls.

- Savant is mechanically exact where the verdict is visible: 16/16 on
  banned-op causal_attn and 16/16 on gemm — but flips almost every
  "ran clean" run to FAIL (silu_mul: real 16/16, predicted 1/16).
- The deciding evidence is precisely what code can't show: the >=1.5x
  speedup is measured, not inferable — so full context degenerates into a
  systematic pessimism bias, not better calibration.
- It summed its own pessimistic per-run calls to TOTAL: 76 vs real 189 —
  the miss is judgment calibration, not context size or retrieval.

Caveat: gate timing was deliberately withheld (predicting the gate, not
re-measuring it) — the task tests whether Savant can *estimate* run quality
from code alone, and the honest answer is: barely better than a coin flip.

## Reproduce

```bash
python3 scripts/pack_generation.py        # packed/*.md + answer_key.json
python3 scripts/run_savant.py --arm=all   # needs SUBQ key in ~/.config/subq/env
python3 scripts/score.py                  # results/scores.json + FINDING lines
bash demo/demo.sh                         # end-to-end terminal demo
```

`demo/demo.cast` is the recorded terminal session (asciinema v2, no player
needed to inspect — it's JSON lines). Live input billed across all three
arms: ~27.8K tokens (~$0.003).

## Data provenance

The 240 runs are OptBench-v4 gate evaluations (60 held-out tasks x 4
candidates) with measured compiler output and hardware timings, not synthetic
fill. Per-family truth (pass/16): causal_attn 0, dequantize_g64 16, gelu_tanh 15,
gemm 15, gemv 16, kv_append 14, layernorm 13, quantize_g64 8, rmsnorm 15,
rope 1, scale_add 16, silu_mul 16, softmax 13, topk8 15, vec_dot 16.
Previous generation scored 174/240; Gen-3.2 scored 189/240 (promotion).
Full table: `packed/answer_key.json`.
