"""
summarize.py

Split benchmark results into one table per query. Nothing is averaged:
every row is one run (variant x n_rows x repeat), with the time and memory
measured inside that run. Aggregating repeats is left to the report.

    python src/summarize.py results/final/benchmark_*_runs.csv --out results/final/summary
"""
import argparse
from pathlib import Path

import pandas as pd

STAGES = ["plain", "init", "encrypt", "compute", "decrypt", "finalize"]
VARIANT_ORDER = ["raw", "A", "B", "paillier", "paillier_packed"]
VARIANT_LABEL = {"raw": "plaintext", "A": "A", "B": "B",
                 "paillier": "C", "paillier_packed": "D"}

# Shown first, in this order; every other column follows unchanged.
LEAD = (["query", "op", "variant", "variant_label", "n_rows", "repeat", "seed", "status",
         "total_latency_s",
         "run_peak_rss_mib", "run_mean_rss_mib",
         "run_peak_rss_increase_mib", "run_mean_rss_increase_mib"]
        + [f"{s}_{m}" for s in STAGES for m in
           ("latency_s", "peak_rss_mib", "mean_rss_mib",
            "peak_rss_increase_mib", "mean_rss_increase_mib")]
        + ["public_context_bytes", "n_terms", "n_ciphertexts", "input_ct_bytes",
           "output_ct_bytes", "plain_bytes", "expansion",
           "slot_bits", "values_per_ciphertext",
           "max_abs_err", "max_rel_err", "mean_rel_err"])


def main():
    p = argparse.ArgumentParser(description="One CSV per query, every run kept.")
    p.add_argument("runs", nargs="+", help="benchmark *_runs.csv files")
    p.add_argument("--out", required=True, help="output folder")
    args = p.parse_args()

    runs = pd.concat([pd.read_csv(f) for f in args.runs], ignore_index=True)
    runs = runs[runs["status"] != "skipped"]
    # each benchmark call also runs plaintext: keep one plaintext run per (query, rows, repeat)
    raw = runs["variant"] == "raw"
    runs = pd.concat([runs[~raw],
                      runs[raw].drop_duplicates(["query", "n_rows", "repeat"], keep="first")])
    runs["variant_label"] = runs["variant"].map(VARIANT_LABEL).fillna(runs["variant"])
    order = {v: i for i, v in enumerate(VARIANT_ORDER)}
    runs = runs.sort_values(["query", "n_rows", "variant", "repeat"],
                            key=lambda c: c.map(order) if c.name == "variant" else c)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for qname, table in runs.groupby("query", sort=False):
        table = table.dropna(axis=1, how="all")
        cols = [c for c in LEAD if c in table] + [c for c in table if c not in LEAD]
        path = out / f"{qname}.csv"
        table[cols].to_csv(path, index=False)
        print(f"{path}  ({len(table)} runs)")

    failed = runs[runs["status"] == "fail"]
    if len(failed):
        print(f"\nWARNING: {len(failed)} failed runs")


if __name__ == "__main__":
    main()
