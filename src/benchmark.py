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
from backends import CKKSBackend, PaillierBackend, PaillierPackedBackend  # noqa: E402
from experiments import DATA_DICT, run_plaintext  # noqa: E402
from ingestor import download_and_clean_ascincome  # noqa: E402
from metrics import Measure  # noqa: E402

RESULT_COLS = ["query", "target", "group", "level"]

""" Variants """
# backend      - encryption scheme class (backends.py) and its constructor kwargs
# backend_type - name the Collaborator uses to load the public context
# server_dots  - True: collaborator multiplies ciphertexts (dot products)
#                False: owner precomputes products before encryption, collaborator only adds
# max_rows     - skip larger row counts (Paillier encrypts one value per ciphertext: slow)
CKKS_PARAMS = {
    "poly_modulus_degree": 8192,
    "coeff_mod_bit_sizes": (60, 40, 40, 60),
    "global_scale": 2 ** 40,
    "batched": True,
}
# A finishes corr on the server (n*sxy - sx*sy after the dot products), which needs one
# more multiplicative level than 8192 / (60, 40, 40, 60) provides; same as experiments.setup_fhe.
CKKS_PARAMS_DEEP = {
    **CKKS_PARAMS,
    "poly_modulus_degree": 16384,
    "coeff_mod_bit_sizes": (60, 40, 40, 40, 60),
}
PAILLIER_DECIMALS = 6  # shared by C and D; 6 because PINCP is in units of $100k (6 -> $0.1)


def max_abs_term(dd):
    """Largest |value| of any term (a column or a product of two) under the data dict bounds."""
    m = max((max(abs(lo), abs(hi)) for lo, hi in
             (c.bounds for c in dd.columns.values() if hasattr(c, "bounds"))), default=1)
    return max(m, 1) ** 2


VARIANTS = {
    "A": {
        "description": "CKKS, collaborator computes sums and ciphertext dot products",
        "backend": CKKSBackend, "backend_kwargs": CKKS_PARAMS_DEEP,
        "backend_type": "ckks", "server_dots": True, "max_rows": None,
    },
    "B": {
        "description": "CKKS, owner precomputes products, collaborator only sums",
        "backend": CKKSBackend, "backend_kwargs": CKKS_PARAMS,
        "backend_type": "ckks", "server_dots": False, "max_rows": None,
    },
    "paillier": {
        "description": "Paillier (additive only), owner precomputes products",
        "backend": PaillierBackend, "backend_kwargs": {"key_length": 2048, "decimals": PAILLIER_DECIMALS},
        "backend_type": "paillier", "server_dots": False, "max_rows": 1_000,
    },
    # Variant D: same protocol as "paillier" (C), but ~k values per ciphertext.
    # The collaborator loads it as plain Paillier (backend_type "paillier").
    "paillier_packed": {
        "description": "Paillier with slot packing, owner precomputes products",
        "backend": PaillierPackedBackend,
        "backend_kwargs": {"key_length": 2048, "decimals": PAILLIER_DECIMALS,
                           "max_abs": max_abs_term(DATA_DICT), "max_rows": 60_000},
        "backend_type": "paillier", "server_dots": False, "max_rows": None,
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


def _run_memory(record, stages):
    """
    Memory over ONE whole run (not across repeats):
      run_peak_rss_mib  - highest sample in any stage
      run_mean_rss_mib  - mean of the stage means, weighted by stage duration
      *_increase_mib    - relative to the RSS when the first stage started
    """
    start = record[f"{stages[0]}_start_rss_mib"]
    secs = [record[f"{s}_latency_s"] for s in stages]
    means = [record[f"{s}_mean_rss_mib"] for s in stages]
    record["run_peak_rss_mib"] = max(record[f"{s}_peak_rss_mib"] for s in stages)
    record["run_mean_rss_mib"] = (sum(m * t for m, t in zip(means, secs)) / sum(secs)
                                  if sum(secs) > 0 else means[0])
    record["run_peak_rss_increase_mib"] = record["run_peak_rss_mib"] - start
    record["run_mean_rss_increase_mib"] = record["run_mean_rss_mib"] - start


def ct_nbytes(ct):
    """
    Size of one serialised ciphertext.
    CKKS: bytes. Paillier: (ciphertext_int, exponent) tuple -> bytes of the integer.
    """
    if isinstance(ct, (bytes, bytearray)):
        return len(ct)
    if isinstance(ct, tuple):
        c, _exponent = ct
        return (int(c).bit_length() + 7) // 8
    raise TypeError(f"unknown ciphertext type: {type(ct)}")


def package_nbytes(package):
    return sum(ct_nbytes(ct) for chunks in package["columns"].values() for ct in chunks)


def _errors(raw, he):
    merged = raw.merge(he, on=RESULT_COLS, suffixes=("_raw", "_he"), how="outer")
    merged["abs_err"] = (merged["value_raw"] - merged["value_he"]).abs()
    merged["rel_err"] = merged["abs_err"] / merged["value_raw"].abs().replace(0, np.nan)
    return merged


def run_raw(df, qname, q, dd):
    """Plaintext baseline: same query, no encryption."""
    record = {"variant": "raw", "n_rows": len(df), "query": qname, "op": q.op}
    with Measure("plain") as m:
        result = run_plaintext(df, q, dd)
    _stage(record, m)
    record["total_latency_s"] = m.seconds
    _run_memory(record, ["plain"])
    # server_dots=True lists only the raw columns (no precomputed products)
    record["plain_bytes"] = len(op.required_terms(q, dd, True)) * len(df) * 8
    return record, result


def run_variant(df, qname, q, dd, vname, variant, raw_result):
    """
    One encrypted run, timing each stage separately:
    init -> encrypt -> compute -> decrypt -> finalize.
    """
    n = len(df)
    record = {"variant": vname, "n_rows": n, "query": qname, "op": q.op,
              "scheme": variant["backend_type"], "server_dots": variant["server_dots"]}
    record.update({f"param_{k}": str(v) for k, v in variant["backend_kwargs"].items()})

    # Data owner: key generation + public context for the collaborator
    with Measure("init") as m:
        backend = variant["backend"](**variant["backend_kwargs"])
        owner = do.DataOwner(dd, backend, server_dots=variant["server_dots"])
        public_context = owner.public_context()
        collab = colab.Collaborator(public_context, dd, variant["backend_type"],
                                    server_dots=variant["server_dots"])
    _stage(record, m)
    record["public_context_bytes"] = len(public_context)
    if hasattr(backend, "slot_bits"):  # variant D: packing layout
        record["slot_bits"] = backend.slot_bits
        record["values_per_ciphertext"] = backend.slots
    if variant["backend_type"] == "ckks":
        # Galois keys (needed for rotations in .sum()/.dot()) dominate the CKKS context;
        # this isolates their share. (save_secret_key=True is NOT comparable: TenSEAL
        # then omits the evaluation keys since they can be regenerated from the secret.)
        record["public_context_no_galois_bytes"] = len(
            backend.context.serialize(save_secret_key=False, save_galois_keys=False))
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
    record["output_ct_bytes"] = sum(ct_nbytes(b) for b in response["stats"].values())

    # Data owner: decrypt
    with Measure("decrypt") as m:
        stats = owner.decrypt(response["stats"])
    _stage(record, m)

    # Data owner: validate the returned query and post-process (divide, sqrt, Pearson)
    with Measure("finalize") as m:
        fq = op.Query.from_dict(response["query"])
        op.validate_query(fq, dd)
        rows = op.OPS[fq.op].finalize(fq, dd, stats, n, owner.server_dots)
        he_result = pd.DataFrame(rows, columns=RESULT_COLS + ["value"])
    _stage(record, m)

    stages = ["init", "encrypt", "compute", "decrypt", "finalize"]
    record["total_latency_s"] = sum(record[f"{s}_latency_s"] for s in stages)
    _run_memory(record, stages)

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
                gc.collect()
                try:
                    raw_rec, raw_result = run_raw(sample, qname, q, dd)
                    records.append({**base, **raw_rec, "status": "ok", "error": ""})
                except Exception as e:
                    records.append({**base, "variant": "raw", "n_rows": n, "query": qname,
                                    "op": q.op, "status": "fail",
                                    "error": f"{type(e).__name__}: {e}"})
                    continue

                for vname in variants:
                    max_rows = VARIANTS[vname]["max_rows"]
                    if max_rows is not None and n > max_rows:
                        if rep == 0 and verbose:
                            print(f"[{vname:>8}] n={n:>6} {qname:<25} skipped (max_rows={max_rows})")
                        records.append({**base, "variant": vname, "n_rows": n, "query": qname,
                                        "op": q.op, "status": "skipped",
                                        "error": f"n_rows > max_rows ({max_rows})"})
                        continue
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
                        print(f"[{vname:>8}] n={n:>6} rep={rep} {qname:<25} "
                              f"{rec['status']:<4} {time.perf_counter() - t0:7.2f}s "
                              f"rel_err={rec.get('max_rel_err', float('nan')):.2e}")

    results = pd.DataFrame(records)
    values = pd.concat(values, ignore_index=True) if values else pd.DataFrame()
    return results, values


def benchmark_isolated(args, row_counts):
    """
    Run every (n_rows, repeat, query, variant) in its own fresh Python process.

    Memory is the process RSS, and TenSEAL/SEAL keeps freed memory in its own pool,
    so in one long process a run would start with the previous run's memory still
    held (and the OS reclaiming it mid-run). A fresh process gives every run the same
    clean baseline: imports + loaded data only. No warm-up inside the child, since a
    warm-up would itself fill the memory pool.
    """
    import tempfile
    records, values = [], []
    jobs = [(n, rep, qname, v) for n in row_counts for rep in range(args.repeats)
            for qname in args.queries for v in args.variants]
    with tempfile.TemporaryDirectory() as tmp:
        for i, (n, rep, qname, vname) in enumerate(jobs):
            tag = f"job{i}"
            cmd = [sys.executable, str(Path(__file__).resolve()),
                   "--variants", vname, "--rows", str(n), "--queries", qname,
                   "--repeats", "1", "--seed", str(args.seed + rep), "--no-warmup",
                   "--paillier-max-rows", str(args.paillier_max_rows),
                   "--states", *args.states, "--year", str(args.year),
                   "--out-dir", tmp, "--tag", tag]
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True)
            runs_files = list(Path(tmp).glob(f"benchmark_*_{tag}_runs.csv"))
            if proc.returncode != 0 or not runs_files:
                err = (proc.stderr.strip().splitlines() or ["no output"])[-1]
                records.append({"variant": vname, "n_rows": n, "query": qname, "repeat": rep,
                                "seed": args.seed + rep, "status": "fail", "error": err})
                print(f"[{vname:>8}] n={n:>6} rep={rep} {qname:<25} FAIL  {err}")
                continue
            rec = pd.read_csv(runs_files[0]).assign(repeat=rep)
            if vname != args.variants[0]:  # plaintext: keep one copy per (n, rep, query)
                rec = rec[rec["variant"] != "raw"]
            records.extend(rec.to_dict("records"))
            vals_file = Path(str(runs_files[0]).replace("_runs.csv", "_values.csv"))
            if vals_file.exists() and vals_file.stat().st_size > 1:
                values.append(pd.read_csv(vals_file).assign(repeat=rep))
            he = rec[rec["variant"] == vname]
            status = he["status"].iloc[0] if len(he) else "?"
            err = he["max_rel_err"].iloc[0] if "max_rel_err" in he and len(he) else float("nan")
            print(f"[{vname:>8}] n={n:>6} rep={rep} {qname:<25} {status:<7} "
                  f"{time.perf_counter() - t0:7.2f}s (incl. process start) rel_err={err:.2e}",
                  flush=True)
    results = pd.DataFrame(records)
    values = pd.concat(values, ignore_index=True) if values else pd.DataFrame()
    return results, values


def main():
    parser = argparse.ArgumentParser(description="Benchmark HE variants vs. plaintext.")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--paillier-max-rows", type=int, default=VARIANTS["paillier"]["max_rows"],
                        help="largest row count to run Paillier on (slow: one ciphertext per value)")
    parser.add_argument("--rows", nargs="+", type=int, default=None,
                        help="row counts; default 1k 2k 5k 10k 20k and all rows")
    parser.add_argument("--queries", nargs="+", default=list(QUERIES), choices=list(QUERIES))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--states", nargs="+", default=["MA"])
    parser.add_argument("--year", type=int, default=2018)
    parser.add_argument("--no-warmup", action="store_true",
                        help="skip the discarded warm-up run (first run pays import/alloc costs)")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "results"))
    parser.add_argument("--tag", default="", help="suffix for the output file names")
    parser.add_argument("--isolate", action="store_true",
                        help="run every (rows, repeat, query, variant) in a fresh process "
                             "so memory measurements don't carry over between runs")
    args = parser.parse_args()
    VARIANTS["paillier"]["max_rows"] = args.paillier_max_rows

    df = load_data(args.states, args.year)
    print(f"Loaded {len(df):,} rows ({', '.join(args.states)} {args.year})")
    if args.rows is None:
        args.rows = [1_000, 2_000, 5_000, 10_000, 20_000, len(df)]
    too_big = [n for n in args.rows if n > len(df)]
    if too_big:
        raise ValueError(f"row counts {too_big} exceed available rows ({len(df):,})")

    if args.isolate:
        results, values = benchmark_isolated(args, args.rows)
    else:
        if not args.no_warmup:
            benchmark(df, args.variants, [min(args.rows)], args.queries[:1], 1, args.seed,
                      verbose=False)
        results, values = benchmark(df, args.variants, args.rows, args.queries,
                                    args.repeats, args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else "")
    results_path = out_dir / f"benchmark_{stamp}_runs.csv"  # one row per run, nothing averaged
    values_path = out_dir / f"benchmark_{stamp}_values.csv"
    results.to_csv(results_path, index=False)
    values.to_csv(values_path, index=False)

    print(f"\nWrote {results_path}\nWrote {values_path}")
    failed = results[results["status"] == "fail"]
    if len(failed):
        print(f"\n{len(failed)} failed runs:")
        print(failed[["variant", "n_rows", "query", "error"]].drop_duplicates(
            ["variant", "query", "error"]).to_string(index=False))


if __name__ == "__main__":
    main()
