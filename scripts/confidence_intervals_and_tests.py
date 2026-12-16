"""Confidence intervals and paired tests for the saved cross-validation predictions.

For every run of E4 and E5 (a folder with ``predictions.csv``) it computes:

* 95% bootstrap confidence intervals of the macro F1 and of the accuracy,
  resampling the samples (stratified by class, 2000 resamples);
* for every strategy compared with the reference (DMRs on bins): the paired
  bootstrap interval of the difference in macro F1 and the exact McNemar test
  on the samples classified correctly by only one of the two.

    python scripts/confidence_intervals_and_tests.py
    python scripts/confidence_intervals_and_tests.py --results results --reference e4/dmr_bins

Writes ``results/statistics/intervals.csv`` and ``results/statistics/paired_tests.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score

N_BOOT = 2000
SEED = 42


def load_runs(results: Path) -> dict[str, pd.DataFrame]:
    runs = {}
    for path in sorted(results.glob("e[45]/*/predictions.csv")):
        name = path.parent.relative_to(results).as_posix()
        runs[name] = pd.read_csv(path).set_index("sample_id").sort_index()
    if not runs:
        raise SystemExit(f"No predictions.csv found under {results}/e4 or {results}/e5")
    return runs


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def stratified_resamples(y: pd.Series, rng: np.random.Generator) -> list[np.ndarray]:
    """Indices of bootstrap resamples that keep the number of samples of every class."""
    groups = [np.flatnonzero(y.to_numpy() == c) for c in sorted(y.unique())]
    return [np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
            for _ in range(N_BOOT)]


def interval(values: list[float]) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default="results")
    parser.add_argument("--reference", default="e4/dmr_bins")
    args = parser.parse_args(argv)
    results = Path(args.results)
    runs = load_runs(results)

    first = next(iter(runs.values()))
    y = first["y_true"]
    for name, run in runs.items():
        if not run.index.equals(first.index) or not run["y_true"].equals(y):
            raise SystemExit(f"{name}: the runs must contain the same samples")
    resamples = stratified_resamples(y, np.random.default_rng(SEED))

    rows = []
    for name, run in runs.items():
        t, p = run["y_true"].to_numpy(), run["y_pred"].to_numpy()
        f1s = [macro_f1(t[i], p[i]) for i in resamples]
        accs = [accuracy_score(t[i], p[i]) for i in resamples]
        rows.append({"run": name, "n": len(t), "correct": int((t == p).sum()),
                     "macro_f1": macro_f1(t, p), "macro_f1_low": interval(f1s)[0],
                     "macro_f1_high": interval(f1s)[1], "accuracy": accuracy_score(t, p),
                     "accuracy_low": interval(accs)[0], "accuracy_high": interval(accs)[1]})
    intervals = pd.DataFrame(rows)

    if args.reference not in runs:
        raise SystemExit(f"Reference {args.reference!r} not found; runs: {sorted(runs)}")
    ref = runs[args.reference]
    t = ref["y_true"].to_numpy()
    ok_ref = ref["y_pred"].to_numpy() == t
    tests = []
    for name, run in runs.items():
        if name == args.reference:
            continue
        p = run["y_pred"].to_numpy()
        ok = p == t
        diffs = [macro_f1(t[i], p[i]) - macro_f1(t[i], ref["y_pred"].to_numpy()[i])
                 for i in resamples]
        only_ref, only_run = int((ok_ref & ~ok).sum()), int((~ok_ref & ok).sum())
        discordant = only_ref + only_run
        p_value = binomtest(only_run, discordant, 0.5).pvalue if discordant else 1.0
        tests.append({"run": name, "reference": args.reference,
                      "macro_f1_difference": macro_f1(t, p) - macro_f1(t, ref["y_pred"].to_numpy()),
                      "difference_low": interval(diffs)[0], "difference_high": interval(diffs)[1],
                      "correct_only_reference": only_ref, "correct_only_run": only_run,
                      "mcnemar_p": p_value})
    paired = pd.DataFrame(tests)

    out = results / "statistics"
    out.mkdir(parents=True, exist_ok=True)
    intervals.to_csv(out / "intervals.csv", index=False)
    paired.to_csv(out / "paired_tests.csv", index=False)
    pd.set_option("display.width", 200)
    print(intervals.round(3).to_string(index=False))
    print()
    print(paired.round(3).to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
