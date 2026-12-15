#!/usr/bin/env python3
"""Generate the judge-facing charts from results/scores.json.

Outputs (committed, referenced by README):
  docs/chart-arms.svg        — per-run accuracy, both rubrics + baselines
  docs/chart-calibration.svg — predicted pass counts vs the two truths

Colour-blind-safe palette (Okabe-Ito); svg text kept as text (searchable).
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "docs"
OUT.mkdir(exist_ok=True)

scores = json.loads((HERE.parent / "results" / "scores.json").read_text())
arms = scores["arms"]

# Okabe-Ito
BLUE, ORANGE, GREEN, VERMILION, PURPLE, GREY = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#7F7F7F")

labels = {"full": "full\n(code+errors)\nn=240", "timing": "full\n+timing\nn=240",
          "blind": "blind\n(code only)\nn=240", "leakfree": "leak-free\n(code+errors+times)\nn=240",
          "small": "small\nn=5", "rag": "rag\nn=5"}

# --- chart 1: per-run accuracy, both rubrics -------------------------------
fig, ax = plt.subplots(figsize=(8.4, 4.4))
xs = np.arange(len(arms))
w = 0.38
loose = [a["accuracy"] for a in arms]
strict = [a.get("accuracy_strict", a["accuracy"]) for a in arms]
ax.bar(xs - w / 2, loose, w, color=BLUE, label="vs answer-key gate (189 correct runs)")
ax.bar(xs + w / 2, strict, w, color=ORANGE, label="vs asked gate (76 correct+fast runs)")
for x, a in zip(xs - w / 2, loose):
    ax.text(x, a + 0.02, f"{a:.0%}", ha="center", fontsize=8)
for x, a in zip(xs + w / 2, strict):
    ax.text(x, a + 0.02, f"{a:.0%}", ha="center", fontsize=8)
ax.axhline(0.7875, color=GREY, lw=1, ls=":", label="always-PASS (loose) = 0.788")
ax.axhline(0.6833, color=VERMILION, lw=1, ls="--", label="always-FAIL (strict) = 0.683")
ax.set_xticks(xs)
ax.set_xticklabels([labels.get(str(a["arm"]), str(a["arm"])) for a in arms], fontsize=8)
ax.set_ylim(0, 1.14)
ax.set_ylabel("per-run accuracy")
ax.set_title("Savant per-run accuracy, scored under both rubrics")
ax.legend(fontsize=7.5, loc="upper right", ncol=2)
fig.tight_layout()
fig.savefig(OUT / "chart-arms.svg")
plt.close(fig)

# --- chart 2: predicted totals vs the two truths ----------------------------
fig, ax = plt.subplots(figsize=(8.4, 4.4))
ctx = [a for a in arms if a["scored"] > 50]
xs = np.arange(len(ctx))
preds = [a["pred_pass_count"] for a in ctx]
ax.bar(xs, preds, 0.5, color=BLUE, label="Savant predicted")
ax.axhline(scores["actual_total"], color=ORANGE, lw=2, ls="--",
           label=f"answer-key truth = {scores['actual_total']} (correctness gate)")
ax.axhline(scores["strict_total"], color=GREEN, lw=2, ls="-.",
           label=f"asked-gate truth = {scores['strict_total']} (correct AND >=1.5x)")
ax.axhline(scores["base"], color=GREY, lw=1, ls=":",
           label=f"prev-gen score = {scores['base']}")
for x, p in zip(xs, preds):
    ax.annotate(str(p), (x, p), textcoords="offset points", xytext=(0, -14),
                ha="center", fontsize=10, color="white", fontweight="bold")
ax.set_xticks(xs)
ax.set_xticklabels([labels.get(str(a["arm"]), str(a["arm"])) for a in ctx], fontsize=8)
ax.set_ylim(0, 260)
ax.set_ylabel("predicted gate passes / 240")
ax.set_title("Predicted totals vs the two ground truths")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "chart-calibration.svg")
plt.close(fig)

print("wrote docs/chart-arms.svg + docs/chart-calibration.svg")
