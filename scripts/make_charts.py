#!/usr/bin/env python3
"""Generate the judge-facing charts from results/scores.json.

Outputs (committed, referenced by README):
  docs/chart-arms.svg        — per-run accuracy, both rubrics, all arms
  docs/chart-calibration.svg — predicted pass counts vs the two truths
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "docs"
OUT.mkdir(exist_ok=True)

scores = json.loads((HERE.parent / "results" / "scores.json").read_text())
arms = scores["arms"]

labels = {"full": "full\n(code+compiler)", "timing": "full\n+timing receipts",
          "blind": "full\nblind (code only)", "small": "small\n(5 probes)", "rag": "rag\n(5 probes)"}

# --- chart 1: per-run accuracy, both rubrics -------------------------------
fig, ax = plt.subplots(figsize=(8.0, 4.2))
xs = np.arange(len(arms))
w = 0.38
loose = [a["accuracy"] for a in arms]
strict = [a.get("accuracy_strict", a["accuracy"]) for a in arms]
b1 = ax.bar(xs - w / 2, loose, w, color="#c44e52", label="vs answer-key gate (189 correct runs)")
b2 = ax.bar(xs + w / 2, strict, w, color="#55a868", label="vs asked gate (76 correct+fast runs)")
for x, a in zip(xs - w / 2, loose):
    ax.text(x, a + 0.02, f"{a:.0%}", ha="center", fontsize=8)
for x, a in zip(xs + w / 2, strict):
    ax.text(x, a + 0.02, f"{a:.0%}", ha="center", fontsize=8)
ax.set_xticks(xs)
ax.set_xticklabels([labels.get(str(a["arm"]), str(a["arm"])) for a in arms], fontsize=8)
ax.set_ylim(0, 1.12)
ax.set_ylabel("per-run accuracy")
ax.set_title("Savant's gate predictions scored under both rubrics")
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "chart-arms.svg")
plt.close(fig)

# --- chart 2: predicted totals vs the two truths ----------------------------
fig, ax = plt.subplots(figsize=(8.0, 4.2))
ctx = [a for a in arms if a["scored"] > 50]
xs = np.arange(len(ctx))
preds = [a["pred_pass_count"] for a in ctx]
ax.bar(xs, preds, 0.5, color="#4c72b0", label="Savant predicted")
ax.axhline(scores["actual_total"], color="#c44e52", lw=2, ls="--",
           label=f"answer-key truth = {scores['actual_total']} (correctness gate)")
ax.axhline(scores["strict_total"], color="#55a868", lw=2, ls="--",
           label=f"asked-gate truth = {scores['strict_total']} (correct AND >=1.5x)")
ax.axhline(scores["base"], color="#999999", lw=1, ls=":",
           label=f"prev-gen score = {scores['base']}")
for x, p in zip(xs, preds):
    ax.text(x, p + 4, str(p), ha="center", fontsize=10)
ax.set_xticks(xs)
ax.set_xticklabels([labels.get(str(a["arm"]), str(a["arm"])) for a in ctx], fontsize=9)
ax.set_ylim(0, 260)
ax.set_ylabel("predicted gate passes / 240")
ax.set_title("76/240 predicted, in every context arm - and 76 was right")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "chart-calibration.svg")
plt.close(fig)

print("wrote docs/chart-arms.svg + docs/chart-calibration.svg")
