# Track 2: failure taxonomy and triage rules

## Gen-3.2 taxonomy (240 runs)

Gate labels follow the corpus gate convention: `win`/`pass`, and `fail` whose reason starts with `speedup`, count as gate pass. Other `fail` outcomes count as gate fail.

| Observed category | Count | Gate result | Notes |
|---|---:|---|---|
| Explicit `pass` verdict, empty reason | 76 | Pass | No failure reason recorded |
| `fail` reason begins `speedup` | 113 | Pass | Correctness passed; failed speed threshold is still a gate pass under the recorded gate convention |
| `RuntimeError` | 24 | Fail | Runtime/device/shape-type failures |
| `uniform` reason | 12 | Fail | Uniform-output correctness failure |
| `banned` reason | 6 | Fail | Banned delegation/operator failure |
| `TypeError` | 5 | Fail | Runtime/API argument/type failure |
| `extremes` reason | 2 | Fail | Extreme-input correctness failure |
| `AttributeError` | 1 | Fail | Runtime/API failure |
| `IndexError` | 1 | Fail | Runtime/indexing failure |
| **Total** | **240** | **189 pass / 51 fail** | Categories use the recorded reason/verdict grouping |

The requested SubQ Savant call was made once against all 240 rows. Its usage reports 27,712 input tokens and 3,500 output tokens, all marked as reasoning tokens; the response contained no textual message. `results/taxonomy.json` preserves that actual empty response and usage instead of inventing a model answer. Consequently, the analysis and mechanically checkable rule below are independently computed from the corpus, not represented as Savant-derived output. The API usage record does not include a price, so spend cannot be verified from these fields.

## Deterministic triage rule

Applied in order using only `reason` text:

1. If the trimmed reason starts case-insensitively with `speedup`, predict gate **pass**.
2. Otherwise, if the trimmed reason is non-empty, predict gate **fail**.
3. Otherwise predict gate **pass**.

This rule is intentionally transparent, but it is not a prospective source-code quality predictor: the evaluation reason is produced by the same gate/evaluation process and is highly label-revealing. Accuracy here measures classification of available records, not prediction before execution. `source` is not used. `scripts/apply_rules.py` excludes rows with no recognized verdict from metric denominators and records their count. The baseline predicts the majority gate class separately for each generation.

## Results

| Generation | N scored | Unknown labels excluded | Method | Precision (pass) | Recall (pass) | Accuracy |
|---|---:|---:|---|---:|---:|---:|
| Gen-3.2 | 240 | 0 | Rules | 1.000 | 1.000 | 1.000 |
| Gen-3.2 | 240 | 0 | Majority | 0.787 | 1.000 | 0.787 |
| g33 | 240 | 0 | Rules | 1.000 | 1.000 | 1.000 |
| g33 | 240 | 0 | Majority | 0.692 | 1.000 | 0.692 |
| g331 | 239 | 1 | Rules | 1.000 | 1.000 | 1.000 |
| g331 | 239 | 1 | Majority | 0.736 | 1.000 | 0.736 |
| g34 | 237 | 3 | Rules | 1.000 | 1.000 | 1.000 |
| g34 | 237 | 3 | Majority | 0.768 | 1.000 | 0.768 |

The executable source of the results is `scripts/apply_rules.py`; per-generation confusion counts are in `results/rules_eval.json`. Re-run with `python3 scripts/apply_rules.py` (stdlib only).

## Limits

- The live model call did not yield usable text; acceptance requiring a non-empty Savant answer is therefore not met.
- The rule reads `reason`, which can encode the gate outcome directly. Perfect held-out scores should not be interpreted as useful unseen-run prediction or causal evidence.
- Generation data and rules share the same evaluation convention; no prospective or distribution-shift evaluation was performed.
- Majority baseline uses the labels in each evaluation generation, rather than a baseline fixed from Gen-3.2.
- No billed cost was returned in usage, so the <$0.02 spend condition cannot be independently certified.

## Update (live Savant taxonomy landed + prospective source-only arm)

The retry with a larger output budget returned a real Savant taxonomy
(`results/taxonomy.json`, 27,612 input / 21,541 output tokens): 76 clean
wins, 113 speed-limited near-misses (fail on <1.5x but counted pass by the
gate), 6 banned-delegation, 13 correctness, 31 execution. (Savant's own
summary line counted 190/50 vs the true 189/51 - an off-by-one worth
reporting honestly.) The actionable fraction: ~47% of all runs (69% of the
164 strict fails) are near-miss speed cases, not broken code.

A prospective source-only classifier was added to `apply_rules.py`
(`predict_source_only`): banned-delegation patterns
(torch.cat/stack/pad/matmul/@/bmm/einsum) predict fail; anything else
predicts pass. It uses only `source` - no `reason`, no timing - so it is a
genuinely pre-gate rule:

Measured honestly (McNemar exact test on discordant
pairs vs the majority baseline; fail-call counts are small by design):

| Generation | source_only acc | majority | fail calls | rules>base | base>rules | exact p |
|---|---:|---:|---:|---:|---:|---:|
| Gen-3.2 (in-sample) | 0.808 | 0.787 | 5 | 5 | 0 | 0.063 |
| g33 | 0.696 | 0.692 | 3 | 2 | 1 | 1.00 |
| g331 | 0.770 | 0.736 | 8 | 8 | 0 | 0.008 |
| g34 | 0.797 | 0.768 | 7 | 7 | 0 | 0.016 |

Significant on two of three held-out generations, null on g33 (a 1-run
margin); Gen-3.2 is in-sample since the patterns were mined from it.

The earlier `reason`-keyed rule stays in the table above with its
label-revealing caveat; it measures record classification, not prediction.
