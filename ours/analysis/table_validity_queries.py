"""
Creates a LaTeX table of validity and queries, read from the csv files in --data-dir.

Usage:
    python3 ours/analysis/create_latex_table_validity_queries.py --methods TRACE LXR Random Baseline_heuristic`
"""
import argparse
from pathlib import Path

import pandas as pd

files = ["runs_fix_extensions.csv", "lxr_runs.csv", "baseline_random_results.csv"]
tasks = ["pushout_top50", "targeted_r2_50"]
methods = ["TRACE", "GECE", "Greedy", "LXR", "Baseline_heuristic", "Random"]
names = {"LXR": "LXR (adapted)", "Baseline_heuristic": "Heuristic"}


def load_means(data_dir, methods):
    df = pd.concat([pd.read_csv(data_dir / f) for f in files])
    df = df[df.experiment.isna() | (df.experiment == "fix_grid")]
    df = df[df.task.isin(tasks)]

    missing = [m for m in methods if m not in set(df.method)]
    if missing:
        raise SystemExit(f"No results for: {', '.join(missing)}. "
                         f"Available: {', '.join(sorted(df.method.unique()))}")
    df = df[df.method.isin(methods)]

    # average over seeds, then keep dataset/model pairs that all methods ran on
    df = df.groupby(["task", "dataset", "model", "method"], as_index=False)[["validity", "queries"]].mean()
    count = df.groupby(["task", "dataset", "model"]).method.transform("count")
    df = df[count == len(methods)]

    return df.groupby(["task", "method"])[["validity", "queries"]].mean()


def number(x):
    # one decimal for small query counts, none for large ones
    return f"{x:.1f}" if x < 10 else f"{x:.0f}"


def print_table(means, methods):
    best = {task: means.loc[task].validity.max() for task in tasks}

    print(r"""\begin{table}[t]
\centering
\begin{tabular}{lrrrr}
\toprule
 & \multicolumn{2}{c}{Push-out} & \multicolumn{2}{c}{Push-out)} \\
\cmidrule(lr){2-3} \cmidrule(lr){4-5}
Method & Validity (\%) & Queries & Validity (\%) & Queries \\
\midrule""")

    for method in methods:
        cells = [names.get(method, method)]
        for task in tasks:
            row = means.loc[(task, method)]
            validity = f"{100 * row.validity:.1f}"
            if row.validity == best[task]:
                validity = r"\textbf{" + validity + "}"
            cells += [validity, number(row.queries)]
        print(" & ".join(cells) + r" \\")

    print(r"""\bottomrule
\label{tab:validity-queries}
\end{tabular}
\end{table}""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default="ours/results/")
    parser.add_argument("--methods", nargs="+", default=methods,
                        help="methods to put in the table, in this order")
    args = parser.parse_args()

    selected = list(dict.fromkeys(args.methods))
    print_table(load_means(args.data_dir, selected), selected)