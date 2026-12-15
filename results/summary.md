# Live Savant results — Gen-3.2 postmortem

Model: `subq-savant-1.4` via `https://api.subq.ai/v1/responses`. Run date: 2026-12-15 (America/Chicago).
Raw responses + verbatim `usage` objects: `full.json`, `small.json`, `rag.json`.

## Arms

| arm | prompts | input tokens | output tokens | scored | accuracy | predicted TOTAL |
|-----|---------|-------------:|--------------:|-------:|---------:|----------------|
| full | 1 (all 240 runs) | 24,665 | 9,503 | 240 | **0.529** (127/240) | 76/240 |
| small | 5 probes | 1,411 | 19,612 | 5 | 0.600 (3/5) | ~173/240 (anchored to prior gen) |
| rag | 5 probes + neighbors | 1,726 | 29,410 | 5 | 0.800 (4/5) | ~174/240 |

Total input billed across arms: ~27.8K tokens (~$0.003 at ~$0.10/M — well under the $3 budget). Output was mostly `reasoning_tokens` (Savant is a reasoning model; see `usage.output_tokens_details`).

## Per-family anatomy of the full-context run

Truth is the measured gate (correct AND >=1.5x speedup; Gen-3.2 = 189/240):

| family | truth | predicted | correct |
|--------|------:|----------:|--------:|
| causal_attn | 0 | 0 | 16/16 |
| dequantize_g64 | 16 | 5 | 5/16 |
| gelu_tanh | 15 | 4 | 5/16 |
| gemm | 15 | 15 | 16/16 |
| gemv | 16 | 12 | 12/16 |
| kv_append | 14 | 4 | 6/16 |
| layernorm | 13 | 3 | 6/16 |
| quantize_g64 | 8 | 4 | 12/16 |
| rmsnorm | 15 | 5 | 6/16 |
| rope | 1 | 1 | 16/16 |
| scale_add | 16 | 9 | 9/16 |
| silu_mul | 16 | 1 | 1/16 |
| softmax | 13 | 4 | 7/16 |
| topk8 | 15 | 4 | 5/16 |
| vec_dot | 16 | 5 | 5/16 |

## Quoted Savant output (full arm, verbatim excerpt)

```
0: FAIL
1: FAIL
...
219: PASS
228: PASS
235: PASS
236: PASS
237: PASS
238: PASS

TOTAL: 76/240
```

(Full 240-line list is in `results/full.json` → `prompts[0].response`.)
