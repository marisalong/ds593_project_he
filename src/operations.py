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
    if isinstance(term, tuple):
        return 
    parts = term.split(PRODUCT_SEP)
    out = sch.term_values(df, parts[0])
    for p in parts[1:]:
        out = out * sch.term_values(df, p)
    return out

def _baseline_dot(stats):
    return lambda a, b: stats[f"dot[{a},{b}]"]


def _client_dot(stats):
    return lambda a, b: stats[f"sum[{product_term(a, b)}]"]

def _ser(v, backend_type):
    """
    adding a serialization helper"""
    if backend_type == "ckks":
        return v.serialize()
    if backend_type == "paillier":
        try:
            return v.ciphertext(), v.exponent
        except AttributeError:
            print(v)
            input()
            return v
    return v
    
class MeanOp:
    @staticmethod
    def validate(q, dd, server_dots=None):
        sch.validate_term(q.target, dd)
        if q.by is not None:
            if not isinstance(dd[q.by], sch.CategoricalColumn):
                raise ValueError("'by' must be a categorical column")
        if server_dots is False:
            for g in sch._group_terms(q, dd):
                sch.validate_term(product_term(q.target, g), dd)

    @staticmethod
    def requests(q, dd):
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
        return sums, dots, dots

    @staticmethod
    def compute(q, dd, stats, n, backend_type, server_dots=False, centers=None):
        out = {}
        for k, v in stats.items():
            try:
                print(f'now printing {k}')
                input()
                out.update({k: _ser(v, backend_type)})
            except AttributeError as e:
                print(f'Skipping {k}, {e}')
        for g in sch._group_terms(q, dd):
            if g is None:
                out["mean"] = _ser((stats[f"sum[{q.target}]"] * (1.0 / n)), backend_type)
        return out

    @staticmethod
    def finalize(q, dd, stats, n, server_dots=False):
        dot = _client_dot(stats) #if server_dots else _client_dot(stats)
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
    def validate(q, dd, server_dots=None):
        if q.by is not None and dd.kind(q.by) != "categorical":
            raise ValueError("'by' must be a categorical column")

    @staticmethod
    def requests(q, dd):
        return [g for g in sch._group_terms(q, dd) if g is not None], [], []

    @staticmethod
    def compute(q, dd, stats, n, backend_type, 
                server_dots=False, centers=None):
        out = {}
        for g in sch._group_terms(q, dd):  # needs dd, see below
            if g is not None:
                out[f"sum[{g}]"] = stats[f"sum[{g}]"].serialize()
        return out

    @staticmethod
    def finalize(q, dd, stats, n, server_dots=False):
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

def _dot(a_chunks, b_chunks):
        total = a_chunks[0].dot(b_chunks[0])
        for a, b in zip(a_chunks[1:], b_chunks[1:]):
            total += a.dot(b)
        return total

class CorrOp:
    @staticmethod
    def validate(q, dd, server_dots=None):
        sch.validate_term(q.x, dd)
        sch.validate_term(q.y, dd)
        if server_dots is False:
            sch.validate_term(product_term(q.x, q.x), dd)
            sch.validate_term(product_term(q.x, q.y), dd)
            sch.validate_term(product_term(q.y, q.y), dd)

    @staticmethod
    def requests(q, dd):
        """
        returns a list of 
        sums
        dots
        sum_dots
        """
        sums = [q.x, q.y]
        dots = list(dict.fromkeys([(q.x, q.x), (q.y, q.y), (q.x, q.y)]))
        sum_dots = list(dict.fromkeys([(q.x, q.x), (q.y, q.y), (q.x, q.y)]))
        return sums, dots, sum_dots

    @staticmethod
    def compute(q, dd, stats, n, backend_type, 
                server_dots=False, centers=None):
        """Collaborator computation"""
        # dot = _baseline_dot(stats) if server_dots else _client_dot(stats)
        sx = stats[f"sum[{q.x}]"]
        sy = stats[f"sum[{q.y}]"]

        sxx = stats[f"sum[{product_term(q.x, q.x)}]"]
        syy = stats[f"sum[{product_term(q.y, q.y)}]"]
        sxy = stats[f"sum[{product_term(q.x, q.y)}]"]

        if backend_type == "ckks":
            numerator = n * sxy - sx * sy
            vx = n * sxx - sx * sx
            vy = n * syy - sy * sy
            return { "numerator": numerator.serialize(),
                        "vx": vx.serialize(),
                        "vy": vy.serialize()
                    }
        # approximation based on centers
        elif backend_type == "paillier" and centers is not None:
            cx, cy = centers # plaintext to allow for multiplication
            numerator = n * sxy - (cx * sy + cy * sx - cx * cy)
            vx = n * sxx - (2 * cx * sx - cx * cx)
            vy = n * syy - (2 * cy * sy - cy * cy)
            return { "numerator": numerator,
                        "vx": vx,
                        "vy": vy
                    }
        # finish the calculation in finalize
        return {
            "sx": _ser(sx, backend_type),
            "sxx": _ser(sxx, backend_type),
            "sy": _ser(sy, backend_type),
            "syy": _ser(syy, backend_type),
            "sxy": _ser(sxy, backend_type)
        }
        
    @staticmethod
    def finalize(q, dd, stats, n, server_dots=False):
        """Data owner computation"""
        if "numerator" in stats:
            numerator = stats["numerator"]
            vx = stats["vx"]
            vy = stats["vy"]
        else:
            numerator = n * stats['sxy'] - stats['sx'] * stats['sy']
            vx = n * stats['sxx'] - stats['sx'] * stats['sx']
            vy = n * stats['syy'] - stats['sy'] * stats['sy']

        tolerance = 1e-6

        val = (
            numerator / np.sqrt(vx * vy)
            if vx > tolerance and vy > tolerance
            else np.nan
        )
        return [("corr", f"{q.x}~{q.y}", "ALL", "ALL", val)]

    @staticmethod
    def plain(q, dd, df):
        x = pd.Series(sch.term_values(df, q.x))
        y = pd.Series(sch.term_values(df, q.y))
        return [("corr", f"{q.x}~{q.y}", "ALL", "ALL", x.corr(y))]

class StdOp:
    pass

OPS = {"mean": MeanOp, "count": CountOp, "corr": CorrOp, "std": StdOp}

def validate_query(q, dd, server_dots=None):
    """
    prior to running the query, validate all requested fields
    are valid and present
    """
    if q.op not in OPS:
        raise ValueError(f"unsupported op: {q.op}. Allowed: {sorted(OPS)}")
    OPS[q.op].validate(q, dd, server_dots)

def validate_terms():
    """
    in finalize, validate that all of the query terms were shared with the server
    """
    #TODO not implemented yet 
    pass

def required_terms(q, dd, server_dots):
    """
    Returns the fields that are required to perform the
    requested query
    """
    sums, dots, _ = OPS[q.op].requests(q, dd)
    if not server_dots:
        return list(dict.fromkeys(sums + [product_term(a, b) for a, b in dots]))
    return list(dict.fromkeys(sums + [t for pair in dots for t in pair]))
