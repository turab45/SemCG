"""Run the SemCG analysis (Tables 1-2, Figures 2-3 inputs) for every classifier of a dataset."""

import argparse
import gc
import traceback
from pathlib import Path

import torch

from semcg.config import DATASETS, SemCGConfig
from semcg.data import evaluation_cohort, load_datasets, sequential_loader
from semcg.pipeline import run_model
from semcg.reporting import granularity_rows, save_model_outputs, save_run_tables, summary_row


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="mnms2")
    parser.add_argument("--models", nargs="+", help="Architectures to run (default: all of the dataset).")
    parser.add_argument("--output", type=Path, default=Path("semcg_outputs"), help="Output root; results go to <output>/<dataset>.")
    return parser.parse_args()


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def main():
    args = parse_args()
    cfg = SemCGConfig(dataset=args.dataset, output_root=args.output)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"SemCG | dataset={cfg.dataset} device={cfg.device}\n  data={cfg.data_root}\n  models={cfg.model_root}\n  output={cfg.output_dir}")

    train, val, test = load_datasets(cfg)
    train_loader, eval_loader = sequential_loader(train, cfg), sequential_loader(evaluation_cohort(val, test, train, cfg), cfg)

    summaries, granularity_tables = [], []
    for tag in args.models or cfg.spec.architectures:
        print(f"\n{'=' * 72}\n[{cfg.dataset.upper()}] {tag}\n{'=' * 72}")
        try:
            result = run_model(tag, train_loader, eval_loader, cfg)
            save_model_outputs(result, cfg)
            summaries.append(summary_row(result, cfg))
            granularity_tables.append(granularity_rows(result, cfg))
            save_run_tables(summaries, granularity_tables, cfg.output_dir)
            print(f"[{tag}] done in {result.minutes} min")
        except Exception:
            print(f"[{tag}] FAILED\n{traceback.format_exc()}")
        finally:
            free_memory()
    print(f"\nSaved to {cfg.output_dir}")


if __name__ == "__main__":
    main()
