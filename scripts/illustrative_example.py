"""Step-by-step example of the pipeline on a small artificial dataset.

Six training samples (three normal plasma samples in WGBS BED format and three
lymphoma samples in RRBS methylKit format) and two test samples, on four bins of
chromosome 1. Every step prints its intermediate table, and the tables are also
saved to ``results/illustrative_example`` as CSV files, so the example in the paper can be checked.

    python scripts/illustrative_example.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from lymphdecoder.features.dmr import class_means, naive_dmrs
from lymphdecoder.features.regions import bin_means, feature_matrix
from lymphdecoder.io.readers import make_reader

OUT = Path("results/illustrative_example")
BIN_SIZE = 1000
MIN_CPGS = 2
PHI = 0.5
DELTA = 25.0
N_BINS = 2

POSITIONS = {"B1": [101, 151, 201], "B2": [1101, 1151, 1201],
             "B3": [2101, 2151, 2201], "B4": [3101, 3151, 3201]}

NORMAL = {
    "N1": {"B1": 85, "B2": 15, "B3": 60, "B4": 80},
    "N2": {"B1": 88, "B2": 12, "B3": 55, "B4": 78},
    "N3": {"B1": 82, "B2": 20, "B3": 62, "B4": 84},
    "T2": {"B1": 84, "B2": 18, "B3": 58, "B4": 81},
}
LYMPHOMA = {
    "L1": {"B1": 84, "B2": 70, "B3": 50, "B4": 45},
    "L2": {"B1": 86, "B2": 75, "B3": 48, "B4": 40},
    "L3": {"B1": 83, "B2": 65, "B3": 52, "B4": None},
    "T1": {"B1": 85, "B2": 72, "B3": 49, "B4": 42},
}
TRAIN = {"N1": "Normal", "N2": "Normal", "N3": "Normal",
         "L1": "Lymphoma", "L2": "Lymphoma", "L3": "Lymphoma"}
TEST = {"T1": "Lymphoma", "T2": "Normal"}


def write_bed(path: Path, levels: dict) -> None:
    """WGBS BED: chr, 0-based start, end, methylated reads, total reads (20 reads per CpG)."""
    lines = []
    for b, value in levels.items():
        for i, pos in enumerate(POSITIONS[b]):
            meth = round((value + (i - 1)) * 20 / 100)
            lines.append(f"chr1\t{pos - 1}\t{pos}\t{meth}\t20")
    path.write_text("\n".join(lines) + "\n")


def write_methylkit(path: Path, levels: dict) -> None:
    """RRBS methylKit file; the first CpG of every bin is also measured on the reverse strand."""
    rows = ["chrBase\tchr\tbase\tstrand\tcoverage\tfreqC\tfreqT"]
    for b, value in levels.items():
        if value is None:
            continue
        for i, pos in enumerate(POSITIONS[b]):
            freq = value + (i - 1)
            rows.append(f"chr1.{pos}\tchr1\t{pos}\tF\t30\t{freq:.2f}\t{100 - freq:.2f}")
            if i == 0:
                rev = freq + 4
                rows.append(f"chr1.{pos + 1}\tchr1\t{pos + 1}\tR\t10\t{rev:.2f}\t{100 - rev:.2f}")
    path.write_text("\n".join(rows) + "\n")


def discretize(column: pd.Series, n_bins: int) -> np.ndarray:
    """Equal-frequency bins, as in the feature selection of the pipeline."""
    ranks = column.rank(method="first").to_numpy() - 1
    return (ranks * n_bins // len(column)).astype(int)


def mutual_information(a: np.ndarray, b: np.ndarray) -> float:
    """Mutual information in bits between two discrete vectors."""
    joint = pd.crosstab(a, b).to_numpy() / len(a)
    pa, pb = joint.sum(axis=1, keepdims=True), joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log2(joint[nz] / (pa @ pb)[nz])).sum())


def show(title: str, table: pd.DataFrame, name: str) -> None:
    print(f"\n=== {title} ===")
    print(table.round(2).to_string())
    table.to_csv(OUT / f"{name}.csv")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "raw"
    raw.mkdir(exist_ok=True)

    for name, levels in NORMAL.items():
        write_bed(raw / f"{name}.bed", levels)
    for name, levels in LYMPHOMA.items():
        write_methylkit(raw / f"{name}.txt", levels)

    print("Step 1. Raw input (first lines)")
    print("N1.bed:\n" + "".join((raw / "N1.bed").read_text().splitlines(True)[:3]))
    print("L1.txt:\n" + "".join((raw / "L1.txt").read_text().splitlines(True)[:4]))

    bed, methylkit = make_reader("wgbs_bed"), make_reader("rrbs_methylkit")
    samples = {n: bed.read(raw / f"{n}.bed") for n in NORMAL}
    samples.update({n: methylkit.read(raw / f"{n}.txt") for n in LYMPHOMA})
    show("Step 2. Common format: N1 and L1 (first rows)",
         pd.concat({"N1": samples["N1"].head(3), "L1": samples["L1"].head(3)}), "step2_common")

    values = pd.DataFrame({n: bin_means(df, BIN_SIZE).set_index("start")["mean"]
                           for n, df in samples.items()}).T
    values.columns = [f"B{(s - 1) // BIN_SIZE + 1}" for s in values.columns]
    show("Step 3. Bin values v_r(s)", values, "step3_bins")

    train = {n: samples[n] for n in TRAIN}
    means = class_means(train, TRAIN, BIN_SIZE, MIN_CPGS, PHI)
    means.index = [f"B{(s - 1) // BIN_SIZE + 1}" for s in means.index.get_level_values("start")]
    means["difference"] = (means["Lymphoma"] - means["Normal"]).abs()
    show("Step 4. Class means and differences (training samples only)", means, "step4_class_means")

    dmrs = naive_dmrs(class_means(train, TRAIN, BIN_SIZE, MIN_CPGS, PHI), DELTA).reset_index()
    names = {f"chr1_{s}_{e}": f"B{(s - 1) // BIN_SIZE + 1}" for s, e in zip(dmrs["start"], dmrs["end"])}
    print(f"\nDMRs with |difference| >= {DELTA}: {sorted(names.values())}")

    X = feature_matrix(samples, dmrs[["chr", "start", "end"]]).rename(columns=names)
    X_train, X_test = X.loc[list(TRAIN)], X.loc[list(TEST)]
    medians = X_train.median()
    X_train, X_test = X_train.fillna(medians), X_test.fillna(medians)
    show("Step 5. Feature matrix after median imputation (training medians)",
         pd.concat([X_train, X_test]), "step5_features")

    y = pd.Series(TRAIN)
    codes = {f: discretize(X_train[f], N_BINS) for f in X_train.columns}
    labels = y.loc[X_train.index].to_numpy()
    relevance = {f: mutual_information(codes[f], labels) for f in X_train.columns}
    first = max(relevance, key=relevance.get)
    rows = []
    for f in X_train.columns:
        redundancy = mutual_information(codes[f], codes[first]) if f != first else np.nan
        miq = relevance[f] / redundancy if f != first and redundancy > 0 else np.nan
        rows.append({"feature": f, "I(f;y)": relevance[f], "I(f;first)": redundancy, "MIQ": miq})
    show(f"Step 6. mRMR on {N_BINS} equal-frequency bins (first feature: {first})",
         pd.DataFrame(rows).set_index("feature"), "step6_mrmr")

    selected = [first]
    model = XGBClassifier(n_estimators=20, max_depth=2, learning_rate=0.3, min_child_weight=0,
                          random_state=42)
    model.fit(X_train[selected], (labels == "Lymphoma").astype(int))
    prob = model.predict_proba(X_test[selected])[:, 1]
    result = pd.DataFrame({"true class": pd.Series(TEST),
                           selected[0]: X_test[selected[0]],
                           "P(Lymphoma)": prob,
                           "predicted": np.where(prob >= 0.5, "Lymphoma", "Normal")})
    show(f"Step 7. XGBoost on the selected feature {selected}", result, "step7_prediction")


if __name__ == "__main__":
    main()
