"""Compare two SemCG output directories exactly: every npz array and every CSV.

Usage: python scripts/compare_outputs.py reference_outputs/acdc semcg_outputs/acdc

Arrays must have equal dtype, shape and values (NaN == NaN). CSVs must have equal
columns and equal cells after reading with pandas. The ``minutes`` column records
run time and is reported but not counted as a difference. Files present only in
the second directory are listed as additions. Exit status 1 if anything differs.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TIMING_COLUMNS = {"minutes"}


def compare_npz(reference, candidate):
    differences = []
    with np.load(reference) as old, np.load(candidate) as new:
        for key in sorted(set(old.files) | set(new.files)):
            if key not in new.files or key not in old.files:
                differences.append(f"{key}: only in {'reference' if key in old.files else 'candidate'}")
                continue
            a, b = old[key], new[key]
            if a.dtype != b.dtype or a.shape != b.shape:
                differences.append(f"{key}: {a.dtype}{a.shape} vs {b.dtype}{b.shape}")
            elif not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
                gap = np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64)))
                differences.append(f"{key}: {np.sum(a != b)} values differ (max |diff| {gap:.3g})")
    return differences


def compare_csv(reference, candidate):
    old, new = pd.read_csv(reference), pd.read_csv(candidate)
    if list(old.columns) != list(new.columns):
        return [f"columns differ: {sorted(set(old.columns) ^ set(new.columns)) or 'order'}"]
    if len(old) != len(new):
        return [f"{len(old)} vs {len(new)} rows"]
    differences, notes = [], []
    for column in old.columns:
        a, b = old[column], new[column]
        unequal = ~((a == b) | (a.isna() & b.isna()))
        if unequal.any():
            message = f"{column}: {int(unequal.sum())} cells differ, e.g. row {unequal.idxmax()}: {a[unequal].iloc[0]!r} vs {b[unequal].iloc[0]!r}"
            (notes if column in TIMING_COLUMNS else differences).append(message)
    return differences + [f"(timing, ignored) {note}" for note in notes]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()

    compared, failed = 0, 0
    for path in sorted(args.reference.iterdir()):
        if path.suffix not in {".npz", ".csv"}:
            continue
        other = args.candidate / path.name
        if not other.is_file():
            print(f"MISSING  {path.name}")
            failed += 1
            continue
        differences = (compare_npz if path.suffix == ".npz" else compare_csv)(path, other)
        real = [d for d in differences if not d.startswith("(timing")]
        compared += 1
        failed += bool(real)
        print(f"{'DIFF ' if real else 'EQUAL'}    {path.name}" + "".join(f"\n           {d}" for d in differences))
    reference_names = {path.name for path in args.reference.iterdir()}
    for path in sorted(args.candidate.iterdir()):
        if path.suffix in {".npz", ".csv"} and path.name not in reference_names:
            print(f"ADDED    {path.name}")
    print(f"\n{compared} files compared, {failed} with differences.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
