"""
operations.py

Holds the available operations for the 
collaborator to run 
"""
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd
import schema as sch
from config.baseline import Config, get_config

PRODUCT_SEP = "*"

@dataclass(frozen=True)
class Query:
    """
    Currently only supports mean, count and correlation
    targe - for mean
    x/y - for correlation
    by - for mean or count to group
    """
    op: str # currently only mean, count and corr
    target: Optional[str] = None
    x: Optional[str] = None
    y: Optional[str] = None
    by: Optional[str] = None

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v is not None}

    def get_name(self):
        """
        get the name of a query
        """
        name = self.op
        if self.target:
            name = name + f'_of-{self.target}'
        if self.x and self.y:
            name = name + f'_of-{self.x}-and-{self.y}'
        if self.by:
            name = name + f'_by-{self.by}'
        return name

    @staticmethod
    def from_dict(d):
        return Query(**d)

def product_term(a, b):
    """
    Canonical name for the plaintext product of two terms.
    - symmetric: (x, y) and (y, x) give the same name
    - an indicator squared is itself (g*g == g), so it reuses sum[g]
    """
    if a == b and sch.parse_term(a)[1] is not None:
        return a
    return PRODUCT_SEP.join(sorted((a, b)))

def derived_values(df, term):
    """Plaintext values for a plain term or a product term. Runs client-side."""
    parts = term.split(PRODUCT_SEP)
    out = sch.term_values(df, parts[0])
    for p in parts[1:]:
        out = out * sch.term_values(df, p)
    return out

def _baseline_dot(stats):
    return lambda a, b: stats[f"dot[{a},{b}]"]


def _client_dot(stats):
    return lambda a, b: stats[f"sum[{product_term(a, b)}]"]
    
class MeanOp:
    @staticmethod
    def validate(q, dd):
        sch.validate_term(q.target, dd)
        if q.by is not None:
            if not isinstance(dd[q.by], sch.CategoricalColumn):
                raise ValueError("'by' must be a categorical column")

    @staticmethod
    def requests(q, dd, server_dots=False):
        """
        Checks the collaborator query to see if it is 
        made up of sums or dot products
        Returns a list of sums to be calculated and dot products
        to be calculated
        """
        sums, dots = [], []
        for g in sch._group_terms(q, dd):
            if g is None:
                sums.append(q.target)
            else:
                sums.append(g)
                dots.append((q.target, g))
        if server_dots:
            return sums, dots
        return sums, dots

    @staticmethod
    def finalize(q, dd, stats, n, server_dots=False):
        dot = _baseline_dot(stats) if server_dots else _client_dot(stats)
        rows = []
        for g in sch._group_terms(q, dd):
            gv, lvl = sch._group_label(q, g)
            if g is None:
                val = stats[f"sum[{q.target}]"] / n
            else:
                count = stats[f"sum[{g}]"]
                # CKKS is approximate: a count of 0 decrypts to ~1e-6.
                val = np.nan if round(count) == 0 else dot(q.target, g) / count
            rows.append(("mean", q.target, gv, lvl, val))
        return rows

    @staticmethod
    def plain(q, dd, df):
        rows = []
        for g in sch._group_terms(q, dd):
            gv, lvl = sch._group_label(q, g)
            if g is None:
                mask = np.ones(len(df), dtype=bool)
            else:
                mask = sch.term_values(df, g).astype(bool)
            val = df.loc[mask, q.target].astype(float).mean() if mask.any() else np.nan
            rows.append(("mean", q.target, gv, lvl, val))
        return rows


class CountOp:
    @staticmethod
    def validate(q, dd):
        if q.by is not None and dd.kind(q.by) != "categorical":
            raise ValueError("'by' must be a categorical column")

    @staticmethod
    def requests(q, dd, server_dots=False):
        return [g for g in sch._group_terms(q, dd) if g is not None], []

    @staticmethod
    def finalize(q, dd, stats, n, server_dots=False):
        dot = _baseline_dot(stats) if server_dots else _client_dot(stats)
        rows = []
        for g in sch._group_terms(q, dd):
            gv, lvl = sch._group_label(q, g)
            rows.append(("count", "n", gv, lvl, float(n) if g is None else stats[f"sum[{g}]"]))
        return rows

    @staticmethod
    def plain(q, dd, df):
        rows = []
        for g in sch._group_terms(q, dd):
            gv, lvl = sch._group_label(q, g)
            rows.append(("count", "n", gv, lvl,
                         float(len(df)) if g is None else float(sch.term_values(df, g).sum())))
        return rows


class CorrOp:
    @staticmethod
    def validate(q, dd):
        sch.validate_term(q.x, dd)
        sch.validate_term(q.y, dd)

    @staticmethod
    def requests(q, dd, server_dots=False):
        if server_dots:
            return [q.x, q.y], list(dict.fromkeys([(q.x, q.x), (q.y, q.y), (q.x, q.y)]))
        return [q.x, q.y], []
    
    @staticmethod
    def finalize(q, dd, stats, n, server_dots=False):
            dot = _baseline_dot(stats) if server_dots else _client_dot(stats)
            # Constant columns / empty-or-full indicators have no defined correlation.
            for t in (q.x, q.y):
                if sch.parse_term(t)[1] is not None and round(stats[f"sum[{t}]"]) in (0, n):
                    return [("corr", f"{q.x}~{q.y}", "ALL", "ALL", np.nan)]
            val = sch._pearson(n, stats[f"sum[{q.x}]"], stats[f"sum[{q.y}]"],
                               dot(q.x, q.x), dot(q.y, q.y), dot(q.x, q.y))
            return [("corr", f"{q.x}~{q.y}", "ALL", "ALL", val)]

    @staticmethod
    def plain(q, dd, df):
        x = pd.Series(sch.term_values(df, q.x))
        y = pd.Series(sch.term_values(df, q.y))
        return [("corr", f"{q.x}~{q.y}", "ALL", "ALL", x.corr(y))]

OPS = {"mean": MeanOp, "count": CountOp, "corr": CorrOp}

def validate_query(q, dd):
    if q.op not in OPS:
        raise ValueError(f"unsupported op: {q.op}. Allowed: {sorted(OPS)}")
    OPS[q.op].validate(q, dd)

def required_terms(q, dd):
    """
    Returns the fields that are required to perform the
    requested query
    """
    sums, dots = OPS[q.op].requests(q, dd)
    return list(dict.fromkeys(sums + [t for pair in dots for t in pair]))


# def finalize(q, dd, stats, n, server_dots=True):
    dot = _baseline_dot(stats) if server_dots else _client_dot(stats)
    return OPS[q.op].finalize(q, dd, stats, n, dot=dot)