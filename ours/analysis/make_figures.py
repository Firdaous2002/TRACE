"""Redraw the original paper's main results figure (its Figure 1) from our per-run CSVs.

Same layout and style as the authors' generate_figures.py: one row per model / dataset
combination, dots for TRACE, GECE and Greedy, panels for validity, queries (log) and
edits (Hamming), bring-in on top and push-out below. Values are means over seeds 42-44.

  fig_original_code.pdf   our runs of the released code (compare with the paper's figure)
  fig_with_correction.pdf the same runs with the loophole correction; TRACE's value with
                          the original code is drawn as an open circle, joined to the new value

  python ours/analysis/make_figures.py          (writes ours/figures/)
"""
import argparse
import csv
import math
import os
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

MODELS = ["sasrec", "bert4rec", "gru4rec"]
MODEL_LABELS = {"sasrec": "SASRec", "bert4rec": "BERT4Rec", "gru4rec": "GRU4Rec"}
DATASETS = ["ml-100k", "ml-1m", "steam", "beauty", "sports"]
DATASET_LABELS = {"ml-100k": "ML-100K", "ml-1m": "ML-1M", "steam": "Steam",
                  "beauty": "Beauty", "sports": "Sports"}
METHODS = ["TRACE", "GECE", "Greedy"]
METHOD_COLOR = {"TRACE": "#d55e00", "GECE": "#0072b2", "Greedy": "#009e73"}   # as in the paper
TASKS = {"targeted_r2_50": "Bring-in", "pushout_top50": "Push-out"}
METRICS = [("validity", "Validity"), ("queries", "Queries (log scale)"), ("hamming", "Edits (Hamming)")]

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")


def read(path, keep):
    with open(path) as f:
        return [r for r in csv.DictReader(f) if keep(r)]


def load():
    """Mean over seeds per (version, task, model, dataset, method)."""
    original = (read(os.path.join(RESULTS, "runs_so_far.csv"), lambda r: True)
                + read(os.path.join(RESULTS, "ml100k_runs.csv"), lambda r: r["folder"] == "e1"))
    fixed = (read(os.path.join(RESULTS, "runs_fix_extensions.csv"), lambda r: r["experiment"] == "fix_grid")
             + read(os.path.join(RESULTS, "ml100k_runs.csv"), lambda r: r["folder"] == "e2" and r["tag"] == "fixtrue"))
    out = {}
    for version, rows in (("original", original), ("fixed", fixed)):
        acc = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r["method"] not in METHODS or r["task"] not in TASKS:
                continue
            key = (version, r["task"], r["model"], r["dataset"], r["method"])
            for m, _ in METRICS:
                if r[m] not in ("", "nan", None):
                    acc[key][m].append(float(r[m]))
        for key, d in acc.items():
            out[key] = {m: st.mean(v) for m, v in d.items()}
    return out


def axis_limits(values, metric):
    if metric == "validity":
        lo = min(values)
        if lo < 0.5:
            return (0.0, 1.05)
        return (math.floor((lo - 0.02) * 20) / 20, 1.01)
    if metric == "queries":
        lo, hi = min(values), max(values)
        ticks = [t for t in (1, 3, 10, 30, 100, 300, 1000, 3000, 10000) if lo / 1.5 <= t <= hi * 1.5]
        return (lo / 1.4, hi * 1.4), ticks
    lo, hi = min(values), max(values)
    return (max(0.9, lo - 0.15), hi + 0.15)


def draw(data, version, path, show_before=False):
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.size"] = 6.5
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 5.3), gridspec_kw={"width_ratios": [1.0, 1.15, 1.0]})
    labels = [f"{MODEL_LABELS[m]} / {DATASET_LABELS[d]}" for m in MODELS for d in DATASETS]
    for row, (task, title) in enumerate(TASKS.items()):
        for col, (metric, xlabel) in enumerate(METRICS):
            ax = axes[row, col]
            allv = []
            for y, (model, dataset) in enumerate((m, d) for m in MODELS for d in DATASETS):
                pts = {meth: data[(version, task, model, dataset, meth)][metric] for meth in METHODS}
                allv += list(pts.values())
                ax.plot(sorted(pts.values()), [y] * 3, color="0.8", linewidth=0.9, zorder=1)
                if show_before:
                    before = data[("original", task, model, dataset, "TRACE")][metric]
                    allv.append(before)
                    if abs(before - pts["TRACE"]) > 1e-9:
                        ax.plot([before, pts["TRACE"]], [y, y], color=METHOD_COLOR["TRACE"],
                                linewidth=0.8, linestyle=(0, (2, 1.5)), zorder=1.5)
                    ax.scatter(before, y, s=14, facecolor="white", edgecolor=METHOD_COLOR["TRACE"],
                               linewidth=0.9, zorder=1.6)
                for meth in METHODS:
                    ax.scatter(pts[meth], y, s=17 if meth == "TRACE" else 13, color=METHOD_COLOR[meth],
                               edgecolor="black", linewidth=0.4, zorder=2)
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels if col == 0 else [])
            ax.invert_yaxis()
            ax.grid(True, axis="x", linestyle="--", alpha=0.3)
            ax.set_axisbelow(True)
            ax.set_title(f"{title} / {xlabel.split(' (')[0]}", fontsize=7, pad=3)
            if metric == "queries":
                ax.set_xscale("log")
                (lo, hi), ticks = axis_limits(allv, metric)
                ax.set_xlim(lo, hi)
                ax.xaxis.set_major_locator(FixedLocator(ticks))
                ax.xaxis.set_major_formatter(FixedFormatter([f"{t:,}" for t in ticks]))
                ax.xaxis.set_minor_locator(NullLocator())
            else:
                ax.set_xlim(*axis_limits(allv, metric))
            if row == 1:
                ax.set_xlabel(xlabel)
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=METHOD_COLOR[m],
                          markeredgecolor="black", markersize=5, label=m) for m in METHODS]
    if show_before:
        handles.append(plt.Line2D([0], [0], marker="o", color=METHOD_COLOR["TRACE"], linestyle=(0, (2, 1.5)),
                                  markerfacecolor="white", markersize=4.5, linewidth=0.8,
                                  label="TRACE, original code"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=[0, 0, 1, 0.975], h_pad=1.2, w_pad=0.6)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight", dpi=250)
    plt.close(fig)
    print("wrote", path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="ours/figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = load()
    missing = [(v, t, m, d, meth) for v in ("original", "fixed") for t in TASKS for m in MODELS
               for d in DATASETS for meth in METHODS if (v, t, m, d, meth) not in data]
    if missing:
        raise SystemExit(f"missing runs: {missing[:5]} ...")
    draw(data, "original", os.path.join(a.out, "fig_original_code.pdf"))
    draw(data, "fixed", os.path.join(a.out, "fig_with_correction.pdf"), show_before=True)


if __name__ == "__main__":
    main()
