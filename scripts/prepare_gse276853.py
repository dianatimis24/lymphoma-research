"""Prepare a subset of GSE276853 (450K arrays) for the processing pipeline.

The processed matrix of GSE276853 identifies the CpGs by probe (cg...) and has a
beta value and a detection p-value per sample. This script

1. reads the diagnosis of every sample from the series matrix file;
2. chooses the first ``--n`` samples (by name) of each requested diagnosis;
3. sets the beta values with a detection p-value above ``--max-pvalue`` to missing;
4. adds the hg19 coordinates of the probes from the GPL13534 annotation;
5. writes one matrix (chr, pos, one column per sample) that the ``matrix`` reader
   reads, and a CSV with the chosen samples and their diagnosis.

    python scripts/prepare_gse276853.py ^
        --processed data/raw/GSE276853/GSE276853_Matrix_worksheet_processed_data.txt.gz ^
        --series-matrix data/raw/GSE276853/GSE276853_series_matrix.txt.gz ^
        --manifest data/raw/GSE276853/GPL13534-11288.txt ^
        --diagnoses DLBCL --n 11 ^
        --output data/raw/GSE276853/GSE276853_subset_hg19.tsv
"""

from __future__ import annotations

import argparse
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def open_text(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path)


def read_diagnoses(series_matrix: Path) -> pd.DataFrame:
    """Title, accession and diagnosis of every sample, from the series matrix file."""
    titles, accessions, characteristics = [], [], []
    with open_text(series_matrix) as f:
        for line in f:
            if line.startswith("!Sample_title"):
                titles = [v.strip('"') for v in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_geo_accession"):
                accessions = [v.strip('"') for v in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                characteristics.append([v.strip('"') for v in line.rstrip("\n").split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                break
    diagnosis = None
    for row in characteristics:
        keys = {v.split(":", 1)[0].strip().lower() for v in row if ":" in v}
        if any(k in ("diagnosis", "disease", "disease state", "tumor type", "entity", "tissue")
               for k in keys):
            diagnosis = [(v.split(":", 1)[1] if ":" in v else v).split(",")[0].strip() for v in row]
            break
    if diagnosis is None:
        print("Characteristics found in the series matrix:", file=sys.stderr)
        for row in characteristics:
            print("  ", row[:3], file=sys.stderr)
        raise SystemExit("No diagnosis line found; tell me which of the lines above is the diagnosis")
    return pd.DataFrame({"title": titles, "accession": accessions, "diagnosis": diagnosis})


def read_manifest(path: Path) -> pd.DataFrame:
    """Probe id, chromosome and hg19 position from the GPL13534 table or the Illumina manifest."""
    with open_text(path) as f:
        for skip, line in enumerate(f):
            fields = line.rstrip("\n").replace(",", "\t").split("\t")
            if ("ID" in fields or "IlmnID" in fields) and "MAPINFO" in fields:
                sep = "\t" if "\t" in line else ","
                break
        else:
            raise SystemExit(f"{path}: no header with ID and MAPINFO found")
    table = pd.read_csv(path, sep=sep, skiprows=skip, dtype=str, low_memory=False,
                        comment=None, on_bad_lines="skip")
    id_col = "ID" if "ID" in table.columns else "IlmnID"
    table = table[[id_col, "CHR", "MAPINFO"]].dropna()
    table = table[table[id_col].str.startswith("cg")]
    table = table[table["MAPINFO"].str.fullmatch(r"\d+")]
    return pd.DataFrame({"probe": table[id_col], "chr": "chr" + table["CHR"].str.replace("chr", ""),
                         "pos": table["MAPINFO"].astype(int)})


def beta_and_pvalue_columns(header: list[str], titles: list[str]) -> dict[str, tuple[int, int | None]]:
    """Column index of the beta value and of the detection p-value of every title."""
    result = {}
    for title in titles:
        pattern = re.compile(rf"(^|\D){re.escape(title)}(\D|$)")
        matches = [i for i, h in enumerate(header) if pattern.search(h)]
        beta = [i for i in matches if "pval" not in header[i].lower()]
        if not beta:
            continue
        b = beta[0]
        pval = [i for i in matches if "pval" in header[i].lower()]
        if not pval and b + 1 < len(header) and "pval" in header[b + 1].lower():
            pval = [b + 1]
        result[title] = (b, pval[0] if pval else None)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Prepare a subset of GSE276853")
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--series-matrix", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--diagnoses", nargs="+", default=["DLBCL"])
    parser.add_argument("--n", type=int, default=11, help="samples per diagnosis")
    parser.add_argument("--max-pvalue", type=float, default=0.01)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    samples = read_diagnoses(args.series_matrix)
    print("Diagnoses in the series matrix:")
    print(samples["diagnosis"].value_counts().to_string())

    with open_text(args.processed) as f:
        header = [h.strip().strip('"') for h in f.readline().rstrip("\n").split("\t")]
    columns = beta_and_pvalue_columns(header, samples["title"].tolist())
    if not columns:
        print("First columns of the processed file:", header[:6], file=sys.stderr)
        raise SystemExit("The sample titles do not match the columns of the processed file")
    samples = samples[samples["title"].isin(columns)]

    chosen = []
    for diagnosis in args.diagnoses:
        part = samples[samples["diagnosis"] == diagnosis].sort_values("title")
        if part.empty:
            raise SystemExit(f"No sample with diagnosis {diagnosis!r}")
        chosen.append(part.head(args.n))
    chosen = pd.concat(chosen)
    print(f"\nChosen samples: {len(chosen)}")
    print(chosen.to_string(index=False))

    use = [0]
    for t in chosen["title"]:
        b, p = columns[t]
        use += [b] + ([p] if p is not None else [])
    data = pd.read_csv(args.processed, sep="\t", usecols=sorted(set(use)), dtype=str)
    probe_col = header[0]
    out = pd.DataFrame({"probe": data[probe_col]})
    for t in chosen["title"]:
        b, p = columns[t]
        beta = pd.to_numeric(data[header[b]], errors="coerce")
        if p is not None:
            pvalue = pd.to_numeric(data[header[p]], errors="coerce")
            beta = beta.where(pvalue <= args.max_pvalue)
        out[t] = beta.to_numpy()
    manifest = read_manifest(args.manifest)
    merged = manifest.merge(out, on="probe").drop(columns="probe")
    merged = merged[merged["chr"].isin([f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"])]
    merged = merged.sort_values(["chr", "pos"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.output, sep="\t", index=False, na_rep="NA")
    chosen.to_csv(args.output.with_name(args.output.stem + "_samples.csv"), index=False)
    missing = merged[chosen["title"]].isna().mean().mean()
    print(f"\n{len(merged)} probes with coordinates written to {args.output}"
          f" ({missing:.1%} of the values missing after the p-value filter)")
    print("Sample columns:", ", ".join(chosen["title"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())