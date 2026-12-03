"""
experiments.py

Hold experiments so that they are easy to re-run
"""
import pandas as pd
import operations as op
import schema as sch

OPS = {"mean": op.MeanOp, "count": op.CountOp, "corr": op.CorrOp}


def validate_query(q, dd):
    if q.op not in OPS:
        raise ValueError(f"unsupported op: {q.op}. Allowed: {sorted(OPS)}")
    OPS[q.op].validate(q, dd)


def required_terms(q, dd):
    sums, dots = OPS[q.op].requests(q, dd)
    return list(dict.fromkeys(sums + [t for pair in dots for t in pair]))


def run_plain(df, q, dd):
    """Ground truth on unencrypted data, driven by the same query spec."""
    validate_query(q, dd)
    return pd.DataFrame(OPS[q.op].plain(q, dd, df), columns=sch.COLS)