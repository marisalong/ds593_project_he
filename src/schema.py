"""
terms.py

Allows the collaborator to select a column or indicator 
instead of hardcoding
"""
from dataclasses import dataclass
from typing import Optional
from enum import Enum
import numpy as np


class ColumnKind(Enum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"

@dataclass(frozen=True)
class Column:
    """
    holds the data kind (numerical/categorical), 
    levels (for categorical only),
    and then min/max (for numeric only)
    """
    kind: ColumnKind
    levels: tuple = ()
    bounds: Optional[tuple] = None 
    # TODO: calulate per-column sensitivity and hold it here for future

    @property
    def terms(self):
        if self.kind == ColumnKind.NUMERIC:
            return [""]
        return [f"=={lvl}" for lvl in self.levels]

class DataDictionary:
    """
    for each column, understand the kind, level/bounds
    """
    def __init__(self, columns):
        self.columns = dict(columns)

    def kind(self, col):
        return self.columns[col].kind

    def all_terms(self):
        return [
            f"{name}{term}"
            for name, col in self.columns.items()
            for term in col.terms
        ]

def parse_term(term):
    if "==" in term:
        col, lvl = term.split("==", 1)
        return col, lvl
    return term, None


def term_values(df, term):
    col, lvl = parse_term(term)
    if lvl is None:
        return df[col].astype(float).to_numpy()
    return (df[col].astype(str) == lvl).astype(float).to_numpy()


def validate_term(term, dd):
    col, lvl = parse_term(term)
    if col not in dd.columns:
        raise ValueError(f"unknown column: {col}")
    if lvl is None:
        if dd.kind(col) != "numeric":
            raise ValueError(f"{col} is categorical; use '{col}==<level>'")
    else:
        if dd.kind(col) != "categorical":
            raise ValueError(f"{col} is not categorical")
        if lvl not in map(str, dd.levels(col)):
            raise ValueError(f"{lvl} is not a level of {col}")

def _group_terms(q, dd):
    """Group indicators for a grouped query, or [None] for ungrouped."""
    if q.by is None:
        return [None]
    return [f"{q.by}=={lvl}" for lvl in dd.levels(q.by)]


def _group_label(q, term):
    return (q.by, parse_term(term)[1]) if term else ("ALL", "ALL")


def _pearson(n, sx, sy, sxx, syy, sxy):
    cov = n * sxy - sx * sy
    vx, vy = n * sxx - sx ** 2, n * syy - sy ** 2
    return cov / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan