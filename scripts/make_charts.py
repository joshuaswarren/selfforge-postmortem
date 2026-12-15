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
matplotlib.rcParams["svg.hashsalt"] = "selfforge-postmortem-v1"  # byte-stable output
import matplotlib.patches as mpatches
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

labels = {"full": "full\n(code+errors;\nlabel in prompt)\nn=240", "timing": "full+timing\n(label in prompt)\nn=240",
          "blind": "blind\n(code only)\nn=240", "leakfree": "leak-free\n(code+errors+times)\nn=240",
          "small": "small\nn=5", "rag": "rag\nn=5",
          "mega": "mega\n(4 gens)\nn=960"}
labelled = {"full", "timing"}  # prompts embedded the gate verdict

# --- chart 1: per-run accuracy, both rubrics -------------------------------
fig, ax = plt.subplots(figsize=(8.4, 4.4))
bar_arms = [a for a in arms if a.get("accuracy") is not None]  # bands is 4-class, shown in chart 2 only
xs = np.arange(len(bar_arms))
w = 0.38
arms_bak = arms
arms = bar_arms
loose = [a["accuracy"] if a["accuracy"] is not None else a.get("band_accuracy", 0) for a in arms]
strict = [a.get("accuracy_strict") if a.get("accuracy_strict") is not None else a.get("band_accuracy", 0) for a in arms]
for i, a in enumerate(arms):
    hatch = "//" if a["arm"] in labelled else ""
    ax.bar(i - w / 2, loose[i], w, color=BLUE, hatch=hatch,
           label="vs answer-key gate (189 correct runs)" if i == 0 else None)
    ax.bar(i + w / 2, strict[i], w, color=ORANGE, hatch=hatch,
           label="vs asked gate (76 correct+fast runs)" if i == 0 else None)
labelled_patch = mpatches.Patch(facecolor="white", edgecolor="black", hatch="//",
                                label="gate label present in prompt")
for x, a in zip(xs - w / 2, loose):
    ax.text(x, a + 0.02, f"{a:.0%}", ha="center", fontsize=8)
for x, a in zip(xs + w / 2, strict):
    ax.text(x, a + 0.02, f"{a:.0%}", ha="center", fontsize=8)
ax.axhline(0.7875, color=GREY, lw=1, ls=":", label="always-PASS (loose) = 0.788")
ax.axhline(0.6833, color=VERMILION, lw=1, ls="--", label="always-FAIL (strict) = 0.683")
ax.set_xticks(xs)
ax.set_xticklabels([labels.get(str(a["arm"]), str(a["arm"])) for a in arms], fontsize=7,
                   rotation=20, ha="right")
ax.set_ylim(0, 1.28)
arms = arms_bak
ax.set_ylabel("per-run accuracy")
ax.set_title("Savant per-run accuracy, scored under both rubrics")
fig.text(0.99, 0.005, "baselines = Gen-3.2 rubrics; mega is scored vs its own"
         " 713/960 truth (always-PASS = 0.743)",
         fontsize=7, ha="right", va="bottom", color="#555555")
handles, lbls = ax.get_legend_handles_labels()
handles.append(labelled_patch)
ax.legend(handles=handles, fontsize=7,
          loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig.tight_layout()
fig.savefig(OUT / "chart-arms.svg", metadata={"Date": None})
plt.close(fig)

# --- chart 2: predicted totals vs the two truths ----------------------------
fig, ax = plt.subplots(figsize=(8.4, 4.4))
ctx = [a for a in arms if a["scored"] > 50 and a["arm"] != "mega"]
xs = np.arange(len(ctx))
preds = [a["pred_pass_count"] for a in ctx]
ax.bar(xs, preds, 0.5, color=BLUE, label="Savant predicted")
ax.axhline(scores["actual_total"], color=ORANGE, lw=2, ls="--",
           label=f"answer-key truth = {scores['actual_total']} (correctness gate)")
ax.axhline(scores["strict_total"], color=GREEN, lw=2, ls="-.",
           label=f"asked-gate truth = {scores['strict_total']} (correct AND >=1.5x)")
ax.axhline(scores["base"], color=GREY, lw=1, ls=":",
           label=f"prev-gen score = {scores['base']}")
for x, a, p in zip(xs, ctx, preds):
    if a["arm"] == "bands":
        # FAST-class count, not gate passes; bar is too short for an inset label.
        ax.annotate(f"{p} FAST", (x, p), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=8, fontweight="bold")
    else:
        ax.annotate(str(p), (x, p), textcoords="offset points", xytext=(0, -14),
                    ha="center", fontsize=9, color="white", fontweight="bold")
ax.set_xticks(xs)
ax.set_xticklabels([labels.get(str(a["arm"]), str(a["arm"])) for a in ctx], fontsize=8,
                   rotation=20, ha="right")
ax.set_ylim(0, 260)
ax.set_ylabel("predicted count / 240 (FAST calls for bands)")
ax.set_title("Predicted totals vs the two ground truths", fontsize=10)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "chart-calibration.svg", metadata={"Date": None},
            bbox_inches="tight")
plt.close(fig)

print("wrote docs/chart-arms.svg + docs/chart-calibration.svg")
