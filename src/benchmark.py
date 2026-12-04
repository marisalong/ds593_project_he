import argparse
import contextlib
import gc
import math
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

import collaborator as colab  # noqa: E402
import data_owner as do  # noqa: E402
import operations as op  # noqa: E402
from experiments import DATA_DICT, run_plain  # noqa: E402
from ingestor import download_and_clean_ascincome  # noqa: E402
from metrics import Measure, package_nbytes  # noqa: E402

RESULT_COLS = ["query", "target", "group", "level"]

""" Variants """
# A: CKKS where the collaborator computes ciphertext x ciphertext products (dot).
# Add B (sum-only CKKS) and Paillier here once they exist.
VARIANTS = {
    "A": {
        "description": "CKKS, collaborator computes sums and ciphertext dot products",
        "owner": do.DataOwner,
        "collab": colab.Collaborator,
        "owner_kwargs": {
            "poly_modulus_degree": 8192,
            "coeff_mod_bit_sizes": (60, 40, 40, 60),
            "global_scale": 2 ** 40,
        },
    },
}

""" Queries """
QUERIES = {
    "mean_PINCP": op.Query(op="mean", target="PINCP"),
    "mean_AGEP": op.Query(op="mean", target="AGEP"),
    "mean_PINCP_by_SEX": op.Query(op="mean", target="PINCP", by="SEX"),
    "mean_WKHP_by_MAR": op.Query(op="mean", target="WKHP", by="MAR"),
    "count_by_SEX": op.Query(op="count", by="SEX"),
    "count_by_INCOME_BRACKET": op.Query(op="count", by="INCOME_BRACKET"),
    "corr_AGEP_WKHP": op.Query(op="corr", x="AGEP", y="WKHP"),
    "corr_AGEP_PINCP": op.Query(op="corr", x="AGEP", y="PINCP"),
    "corr_WKHP_SEX==1": op.Query(op="corr", x="WKHP", y="SEX==1"),
}


""" Data """

def load_data(states, year, min_age=18):
    """
    Load the ACS data and keep only the columns in DATA_DICT.
    The ingestor resolves data/ relative to the cwd, so load from the repo root.
    """
    with contextlib.chdir(REPO_ROOT):
        df = download_and_clean_ascincome(states=states, year=year, horizon="1-Year",
                                          features="all", min_age=min_age,
                                          weighted_columns=False, download=False, info=False)
    df = df.rename(columns={"income_over_50k": "INCOME_BRACKET"})
    df = df[list(DATA_DICT.columns)].dropna().reset_index(drop=True)
    return df


""" Single run """

def _stage(record, m):
    """Flatten a Measure summary into record as <stage>_<metric>."""
    for stage, metrics in m.summary().items():
        for k, v in metrics.items():
            record[f"{stage}_{k}"] = v


def _errors(raw, he):
    merged = raw.merge(he, on=RESULT_COLS, suffixes=("_raw", "_he"), how="outer")
    merged["abs_err"] = (merged["value_raw"] - merged["value_he"]).abs()
    merged["rel_err"] = merged["abs_err"] / merged["value_raw"].abs().replace(0, np.nan)
    return merged


def run_raw(df, qname, q, dd):
    """Plaintext baseline: same query, no encryption."""
    record = {"variant": "raw", "n_rows": len(df), "query": qname, "op": q.op}
    with Measure("plain") as m:
        result = run_plain(df, q, dd)
    _stage(record, m)
    record["total_latency_s"] = m.seconds
    record["plain_bytes"] = len(op.required_terms(q, dd)) * len(df) * 8
    return record, result


def run_variant(df, qname, q, dd, vname, variant, raw_result):
    """
    One encrypted run, timing each stage separately:
    init -> encrypt -> compute -> decrypt -> finalize.
    """
    n = len(df)
    record = {"variant": vname, "n_rows": n, "query": qname, "op": q.op}
    record.update({f"param_{k}": str(v) for k, v in variant["owner_kwargs"].items()})

    # Data owner: key generation + public context for the collaborator
    with Measure("init") as m:
        owner = variant["owner"](dd, **variant["owner_kwargs"])
        public_context = owner.public_context()
        collab = variant["collab"](public_context, dd)
    _stage(record, m)
    record["public_context_bytes"] = len(public_context)
    if hasattr(owner, "context") and hasattr(owner.context, "serialize"):
        # Galois keys (needed for rotations in .sum()/.dot()) dominate the CKKS context;
        # this isolates their share. (save_secret_key=True is NOT comparable: TenSEAL
        # then omits the evaluation keys since they can be regenerated from the secret.)
        record["public_context_no_galois_bytes"] = len(
            owner.context.serialize(save_secret_key=False, save_galois_keys=False))
        record["galois_keys_bytes"] = (record["public_context_bytes"]
                                       - record["public_context_no_galois_bytes"])

    # Data owner: encrypt only the terms the query needs
    with Measure("encrypt") as m:
        package = owner.package(df, q)
    _stage(record, m)
    terms = list(package["columns"])
    record["n_terms"] = len(terms)
    record["n_ciphertexts"] = sum(len(c) for c in package["columns"].values())
    record["input_ct_bytes"] = package_nbytes(package)
    record["plain_bytes"] = len(terms) * n * 8  # float64 per value
    record["expansion"] = record["input_ct_bytes"] / record["plain_bytes"]

    # Collaborator: compute on ciphertexts
    with Measure("compute") as m:
        response = collab.compute(package, q)
    _stage(record, m)
    record["n_output_ct"] = len(response["stats"])
    record["output_ct_bytes"] = sum(len(b) for b in response["stats"].values())

    # Data owner: decrypt
    with Measure("decrypt") as m:
        stats = owner.decrypt(response["stats"])
    _stage(record, m)

    # Data owner: validate the returned query and post-process (divide, sqrt, Pearson)
    with Measure("finalize") as m:
        fq = op.Query.from_dict(response["query"])
        op.validate_query(fq, dd)
        rows = op.OPS[fq.op].finalize(fq, dd, stats, n)
        he_result = pd.DataFrame(rows, columns=RESULT_COLS + ["value"])
    _stage(record, m)

    record["total_latency_s"] = sum(record[f"{s}_latency_s"] for s in
                                    ("init", "encrypt", "compute", "decrypt", "finalize"))

    merged = _errors(raw_result, he_result)
    record["n_results"] = len(merged)
    record["n_nan_mismatch"] = int((merged["value_raw"].isna() != merged["value_he"].isna()).sum())
    record["max_abs_err"] = merged["abs_err"].max()
    record["max_rel_err"] = merged["rel_err"].max()
    record["mean_rel_err"] = merged["rel_err"].mean()
    return record, merged


""" Loop """

def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def benchmark(df, variants, row_counts, queries, repeats, seed, dd=DATA_DICT, verbose=True):
    records, values = [], []
    meta = {"git_commit": git_commit(), "timestamp": datetime.now().isoformat(timespec="seconds")}

    for n in row_counts:
        for rep in range(repeats):
            # same sample for every variant/query within (n, rep) so they're comparable
            sample = df.sample(n=n, random_state=seed + rep).reset_index(drop=True)
            for qname in queries:
                q = QUERIES[qname]
                base = {**meta, "repeat": rep, "seed": seed + rep}
                try:
                    raw_rec, raw_result = run_raw(sample, qname, q, dd)
                    records.append({**base, **raw_rec, "status": "ok", "error": ""})
                except Exception as e:
                    records.append({**base, "variant": "raw", "n_rows": n, "query": qname,
                                    "op": q.op, "status": "fail",
                                    "error": f"{type(e).__name__}: {e}"})
                    continue

                for vname in variants:
                    gc.collect()
                    t0 = time.perf_counter()
                    try:
                        rec, merged = run_variant(sample, qname, q, dd, vname,
                                                  VARIANTS[vname], raw_result)
                        rec.update(status="ok", error="")
                        merged = merged.assign(variant=vname, n_rows=n, query_name=qname,
                                               repeat=rep)
                        values.append(merged)
                    except Exception as e:
                        rec = {"variant": vname, "n_rows": n, "query": qname, "op": q.op,
                               "status": "fail", "error": f"{type(e).__name__}: {e}"}
                        if verbose:
                            traceback.print_exc()
                    records.append({**base, **rec})
                    if verbose:
                        print(f"[{vname:>3}] n={n:>6} rep={rep} {qname:<25} "
                              f"{rec['status']:<4} {time.perf_counter() - t0:7.2f}s "
                              f"rel_err={rec.get('max_rel_err', float('nan')):.2e}")

    results = pd.DataFrame(records)
    values = pd.concat(values, ignore_index=True) if values else pd.DataFrame()
    return results, values


def main():
    parser = argparse.ArgumentParser(description="Benchmark HE variants vs. plaintext.")
    parser.add_argument("--variants", nargs="+", default=["A"], choices=sorted(VARIANTS))
    parser.add_argument("--rows", nargs="+", type=int, default=[1_000, 5_000, 10_000])
    parser.add_argument("--queries", nargs="+", default=list(QUERIES), choices=list(QUERIES))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--states", nargs="+", default=["MA"])
    parser.add_argument("--year", type=int, default=2018)
    parser.add_argument("--no-warmup", action="store_true",
                        help="skip the discarded warm-up run (first run pays import/alloc costs)")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "results"))
    parser.add_argument("--tag", default="", help="suffix for the output file names")
    args = parser.parse_args()

    df = load_data(args.states, args.year)
    print(f"Loaded {len(df):,} rows ({', '.join(args.states)} {args.year})")
    too_big = [n for n in args.rows if n > len(df)]
    if too_big:
        raise ValueError(f"row counts {too_big} exceed available rows ({len(df):,})")

    if not args.no_warmup:
        benchmark(df, args.variants, [min(args.rows)], args.queries[:1], 1, args.seed,
                  verbose=False)

    results, values = benchmark(df, args.variants, args.rows, args.queries,
                                args.repeats, args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else "")
    results_path = out_dir / f"benchmark_{stamp}.csv"
    values_path = out_dir / f"benchmark_{stamp}_values.csv"
    results.to_csv(results_path, index=False)
    values.to_csv(values_path, index=False)

    print(f"\nWrote {results_path}\nWrote {values_path}")
    failed = results[results["status"] != "ok"]
    if len(failed):
        print(f"\n{len(failed)} failed runs:")
        print(failed[["variant", "n_rows", "query", "error"]].drop_duplicates(
            ["variant", "query", "error"]).to_string(index=False))


if __name__ == "__main__":
    main()
