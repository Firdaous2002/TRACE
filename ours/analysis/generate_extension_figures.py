""" Generate 2x3 connected-scatter figures from extension CSV results.
Mirrors the layout and styling of generate_figures.py

Reads the results in 'ours/results/runs_fix_extensions.csv', 'results/lxr_runs.csv', and
'results/baseline_random_results.csv' (one file per method x combo x task) and produces the single figure the paper uses:

    figures/fig_trace_lxr_heuristic_random_combined.{pdf,png}

It is a 2x3 dumbbell / connected-scatter panel: the upper row is bring-in,
the lower row is push-out. In each row, the three panels show Validity,
Queries (log), and Hamming distance. Every row of 15 is one
(dataset, model) combination; the three dots per row are the three methods
(TRACE = beam, LXR = lxr, Heuristic = heuristic, Random = random).
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator


MODELS = ["sasrec", "bert4rec", "gru4rec"]
MODEL_LABELS = {"sasrec": "SASRec", "bert4rec": "BERT4Rec", "gru4rec": "GRU4Rec"}

DATASETS = ["ml-100k", "ml-1m", "steam", "beauty", "sports"]
DATASET_LABELS = {
    "ml-100k": "ML-100K",
    "ml-1m": "ML-1M",
    "steam": "Steam",
    "beauty": "Beauty",
    "sports": "Sports",
}

METHODS = ["TRACE", "LXR", "Heuristic", "Random"]

METHOD_ALIASES = {
    "beam": "TRACE",
    "TRACE": "TRACE",
    "LXR": "LXR",
    "Baseline_heuristic": "Heuristic",
    "Heuristic": "Heuristic",
    "Random": "Random",
}

METHOD_COLOR = {
    "TRACE": "#d55e00",
    "LXR": "#cc79a7",
    "Heuristic": "#56b4e9",
    "Random": "#666666",
}

TASKS = {
    "bringin": {
        "csv_task": "targeted_r2_50",
        "title": "Bring-in",
    },
    "pushout": {
        "csv_task": "pushout_top50",
        "title": "Push-out",
    },
}

TRACE_EXPERIMENTS = {"fix_grid", "task3_Q10000"}

METRICS = ["validity", "queries", "hamming"]


def _load_results(results_dir: Path) -> Dict[str, Any]:
    """Load CSV results and calculate mean metrics across seeds."""

    files = [
        ("runs_fix_extensions.csv", True),
        ("lxr_runs.csv", False),
        ("baseline_random_results.csv", False),
    ]

    results = defaultdict(lambda: defaultdict(list))

    for filename, is_trace in files:
        with (results_dir / filename).open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            for row in reader:
                if is_trace and row.get("experiment"):
                    if row["experiment"] not in TRACE_EXPERIMENTS:
                        continue

                method = METHOD_ALIASES.get(row["method"])
                if method not in METHODS:
                    continue

                key = (
                    row["task"],
                    row["model"],
                    row["dataset"],
                    method,
                )

                for metric in METRICS:
                    value = row.get(metric)

                    if value is not None and value.strip():
                        try:
                            results[key][metric].append(float(value))
                        except ValueError:
                            pass

    # Calculate means across all runs for each combination.
    means = {}

    for key, metrics in results.items():
        means[key] = {
            metric: sum(values) / len(values)
            for metric, values in metrics.items()
            if values
        }

    return means


def _collect_rows(
    results: Dict[str, Any],
    task_key: str,
) -> List[Dict[str, Any]]:
    rows = []
    task = TASKS[task_key]["csv_task"]

    for model in MODELS:
        for dataset in DATASETS:
            points = {
                method: results[(task, model, dataset, method)]
                for method in METHODS
            }

            rows.append({
                "label": f"{MODEL_LABELS[model]} / {DATASET_LABELS[dataset]}",
                "validity": {m: points[m]["validity"] for m in METHODS},
                "queries": {m: points[m]["queries"] for m in METHODS},
                "hamming": {m: points[m]["hamming"] for m in METHODS},
            })

    return rows


def _draw_panel(
    ax_v,
    ax_q,
    ax_h,
    rows: List[Dict[str, Any]],
    task: Dict[str, Any],
) -> None:
    y_positions = list(range(len(rows)))
    labels = [r["label"] for r in rows]

    for y, row in zip(y_positions, rows):
        vv = row["validity"]
        qq = row["queries"]
        hh = row["hamming"]

        for ax, values in zip((ax_v, ax_q, ax_h), (vv, qq, hh)):
            ordered = sorted(values.items(), key=lambda x: x[1])
            ax.plot(
                [v for _, v in ordered],
                [y] * len(ordered),
                color="0.8",
                linewidth=1.1,
                zorder=1,
            )

        for method in METHODS:
            size = 54 if method == "TRACE" else 44

            for ax, values in zip((ax_v, ax_q, ax_h), (vv, qq, hh)):
                ax.scatter(
                    values[method],
                    y,
                    s=size,
                    color=METHOD_COLOR[method],
                    edgecolor="black",
                    linewidth=0.5,
                    zorder=2,
                )

    for ax in (ax_v, ax_q, ax_h):
        ax.set_yticks(y_positions)
        ax.invert_yaxis()
        ax.grid(True, axis="x", linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)

    ax_v.set_yticklabels(labels)
    ax_q.set_yticklabels([])
    ax_h.set_yticklabels([])

    ax_v.set_xlim(0.0, 1.05)

    ax_q.set_xscale("log")
    ax_q.set_xlim(1, 10000)
    query_ticks = [1, 10, 100, 1000, 10000]
    ax_q.xaxis.set_major_locator(FixedLocator(query_ticks))
    ax_q.xaxis.set_major_formatter(
        FixedFormatter([str(v) for v in query_ticks])
    )

    ax_h.set_xlim(0.8, 4.0)

    ax_v.set_title(f"{task['title']} / Validity")
    ax_q.set_title(f"{task['title']} / Queries")
    ax_h.set_title(f"{task['title']} / Hamming")


def fig_combined(results: Dict[str, Any], outdir: Path) -> None:
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.size"] = 9

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18.2, 10.2),
        gridspec_kw={"width_ratios": [1.0, 1.25, 1.0]},
    )

    for row_idx, task_key in enumerate(("bringin", "pushout")):
        rows = _collect_rows(results, task_key)
        _draw_panel(
            axes[row_idx, 0],
            axes[row_idx, 1],
            axes[row_idx, 2],
            rows,
            TASKS[task_key],
        )

    axes[1, 0].set_xlabel("Validity")
    axes[1, 1].set_xlabel("Queries (log scale)")
    axes[1, 2].set_xlabel("Hamming Distance")

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=METHOD_COLOR[m],
            markeredgecolor="black",
            markersize=7,
            label=m,
        )
        for m in METHODS
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(METHODS),
        frameon=False,
        bbox_to_anchor=(0.5, 0.995),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.97])

    outdir.mkdir(parents=True, exist_ok=True)

    pdf = outdir / "fig_trace_lxr_heuristic_random_combined.pdf"
    png = outdir / "fig_trace_lxr_heuristic_random_combined.png"

    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight", dpi=300)
    plt.close(fig)

    print(f"[OK] Wrote {pdf} and {png}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate comparison figures from CSV results."
    )
    parser.add_argument("--results-dir", default="ours/results")
    parser.add_argument("--figures-dir", default="figures")
    args = parser.parse_args()

    results = _load_results(Path(args.results_dir))
    fig_combined(results, Path(args.figures_dir))

    print("Done.")


if __name__ == "__main__":
    main()