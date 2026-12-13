"""Build the manuscript's Tables 1-2 (CSV + LaTeX) and Figures 2, 3 and 5 from SemCG outputs.

Usage: python make_paper_figures.py semcg_outputs [--results-root ROOT] [--destination DIR]
"""

import argparse
from pathlib import Path

from semcg.config import DATASETS, SemCGConfig
from semcg.reporting import figure2_data, figure3_data, figure5_data, latex_table, plot_figure2, plot_figure3, plot_figure5, table1, table2


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("outputs", type=Path, help="Output root of run_semcg.py, containing acdc/ and mnms2/.")
    parser.add_argument("--results-root", type=Path, default=SemCGConfig().results_root, help="Architecture bank root for Figure 5 (default: $CINEMA_RESULTS_ROOT).")
    parser.add_argument("--destination", type=Path, help="Where to write (default: <outputs>/paper).")
    return parser.parse_args()


def main():
    args = parse_args()
    destination = args.destination or args.outputs / "paper"
    destination.mkdir(parents=True, exist_ok=True)
    datasets = [name for name in DATASETS if (args.outputs / name / "semantic_granularity_all.csv").is_file()]

    for name, table, digits, bold in (("table1", table1(args.outputs, datasets), 2, None), ("table2", table2(args.outputs, datasets), 3, ("Cluster KL", "Flip (%)"))):
        table.to_csv(destination / f"{name}.csv")
        (destination / f"{name}.tex").write_text(latex_table(table, digits, bold))
        print(f"{name}:\n{table.round(digits).to_string()}\n")

    shares = {dataset: figure2_data(args.outputs, dataset) for dataset in datasets}
    ranked = {dataset: figure3_data(args.outputs, dataset) for dataset in datasets}
    auc = figure5_data(args.results_root, [DATASETS[dataset] for dataset in datasets])
    for name, data, plot in (("figure2", shares, plot_figure2), ("figure3", ranked, plot_figure3)):
        for dataset, frame in data.items():
            frame.to_csv(destination / f"{name}_{dataset}.csv", index=False)
        for suffix in ("pdf", "png"):
            plot(data, destination / f"{name}.{suffix}")
    auc.to_csv(destination / "figure5.csv", index=False)
    for suffix in ("pdf", "png"):
        plot_figure5(auc, destination / f"figure5.{suffix}")
    print(f"Figure 5 AUC:\n{auc.pivot(index='tag', columns='dataset', values='roc_auc').round(3).to_string()}\n\nWritten to {destination}")


if __name__ == "__main__":
    main()
