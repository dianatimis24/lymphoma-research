"""Split the GSE259312 rate matrix into one file per sample.

GSE259312 provides one gzip-compressed table with the columns ``chrom``,
``position`` and one methylation percentage per sample (EM-seq of plasma
cell-free DNA). Reading all its rows for several samples at once needs a lot of
memory, so the table is read in chunks and the chosen samples are written to
separate files with the columns ``chr``, ``base`` and ``freqC``, which the
``array`` reader of the pipeline reads. Missing values are dropped.

    python scripts/prepare_gse259312.py ^
        --matrix data/raw/GSE259312/GSE259312_Bismark_Methylated_rate.tsv.gz ^
        --samples Young1 Young2 Young3 Young4 Young5 Young6 Young7 Young8 Young9 Young10 Young11 ^
        --output data/raw/GSE259312/samples
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

import pandas as pd

CHUNK_ROWS = 2_000_000


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Split the GSE259312 matrix into one file per sample")
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--samples", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    with gzip.open(args.matrix, "rt") as f:
        header = f.readline().rstrip("\n").split("\t")
    missing = [s for s in args.samples if s not in header]
    if missing:
        raise SystemExit(f"Samples not in the matrix: {missing}; columns: {header}")
    chr_col, pos_col = header[0], header[1]

    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {s: gzip.open(args.output / f"{s}.tsv.gz", "wt") for s in args.samples}
    for out in outputs.values():
        out.write("chr\tbase\tfreqC\n")
    counts = dict.fromkeys(args.samples, 0)
    rows = 0
    try:
        reader = pd.read_csv(args.matrix, sep="\t", usecols=[chr_col, pos_col] + args.samples,
                             dtype={chr_col: str}, chunksize=CHUNK_ROWS)
        for chunk in reader:
            rows += len(chunk)
            for s in args.samples:
                part = chunk[[chr_col, pos_col, s]].dropna()
                part.to_csv(outputs[s], sep="\t", header=False, index=False)
                counts[s] += len(part)
            print(f"{rows:,} rows read", flush=True)
    finally:
        for out in outputs.values():
            out.close()
    print("\nCpGs written per sample:")
    for s, n in counts.items():
        print(f"  {s}: {n:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())