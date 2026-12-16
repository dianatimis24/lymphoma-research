"""E6: leave-one-dataset-out evaluation.

For every dataset whose class is also present in another dataset, the pipeline
is trained on all the other samples and tested on that dataset. If the samples
of the held-out dataset are still recognized, the model learned the class and
not the dataset it came from.

    python scripts/leave_one_dataset_out.py configs/case_study_experiments.yaml

The strategies are those of the ``e4`` section of the configuration. Results:
``results/e6/<strategy>.csv`` (one row per held-out dataset) and
``results/e6/<strategy>_predictions.csv``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace

import pandas as pd

from lymphdecoder.evaluation import cv
from lymphdecoder.experiments import Experiments

logger = logging.getLogger("e6")


def slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name.lower())


def held_out_datasets(meta: pd.DataFrame, labels: pd.Series) -> list[str]:
    """Datasets whose class appears in at least one other dataset."""
    datasets = meta["dataset"]
    result = []
    for d in sorted(datasets.unique()):
        classes = set(labels[datasets == d])
        others = set(labels[datasets != d])
        if classes & others:
            result.append(d)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="E6: leave-one-dataset-out evaluation")
    parser.add_argument("config")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout)

    exp = Experiments(args.config)
    labels = exp.labels
    meta = exp.meta.loc[labels.index]
    targets = held_out_datasets(meta, labels)
    if not targets:
        print("Error: no class is present in more than one dataset", file=sys.stderr)
        return 1
    strategies = exp.section("e4").get("strategies") or [{"name": "DMR bins", "regions": "bins"}]
    out = exp.out("e6")

    for strategy in strategies:
        strategy = dict(strategy)
        name = strategy.pop("name")
        regions = strategy.pop("regions", "bins")
        strategy.setdefault("min_cpgs", exp.min_cpgs(regions))
        cfg = replace(exp.pipeline, **strategy)
        store = exp.store(regions)
        rows, predictions = [], []
        for d in targets:
            test_ids = meta.index[meta["dataset"] == d].tolist()
            train_ids = meta.index[meta["dataset"] != d].tolist()
            logger.info("%s: training without %s (%d samples), testing on it (%d samples)",
                        name, d, len(train_ids), len(test_ids))
            fold = cv.run_fold(store, labels, train_ids, test_ids, cfg,
                               platforms=exp.platforms)
            pred = pd.DataFrame({"sample_id": fold["test_ids"], "held_out": d,
                                 "y_true": fold["y_true"], "y_pred": fold["y_pred"]})
            predictions.append(pred)
            counts = pred["y_pred"].value_counts().to_dict()
            rows.append({"strategy": name, "held_out": d,
                         "class": ", ".join(sorted(pred["y_true"].unique())),
                         "platform": ", ".join(sorted(meta.loc[test_ids, "platform"].unique())),
                         "samples": len(pred), "correct": int((pred["y_true"] == pred["y_pred"]).sum()),
                         "accuracy": float((pred["y_true"] == pred["y_pred"]).mean()),
                         "predicted": "; ".join(f"{k}: {v}" for k, v in sorted(counts.items())),
                         "n_dmrs": fold["n_dmrs"]})
        table = pd.DataFrame(rows)
        table.to_csv(out / f"{slug(name)}.csv", index=False)
        pd.concat(predictions).to_csv(out / f"{slug(name)}_predictions.csv", index=False)
        print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
