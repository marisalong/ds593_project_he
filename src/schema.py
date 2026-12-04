"""
terms.py

Allows the collaborator to select a column or indicator 
instead of hardcoding
"""
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum
import numpy as np

@dataclass(frozen=True)
class NumericColumn:
    bounds: tuple[float, float]
    # sensitivity: Optional[float] = None # TODO: implement for phase 2

    @property
    def terms(self):
        return [""]

@dataclass(frozen=True)
class CategoricalColumn:
    levels: tuple
    # sensitivity: Optional[float] = None # TODO: implement for phase 2

    @property
    def terms(self):
        return [f"=={lvl}" for lvl in self.levels]
    
Column = NumericColumn | CategoricalColumn

@dataclass
class DataDictionary:
    """
    for each column, understand the kind, level/bounds
    """
    columns: dict[str, Column] = field(default_factory=dict)

    def __getitem__(self, col):
        """
        gets a specific column"""
        return self.columns[col]

    def levels(self, col):
        """Levels of a categorical column."""
        column = self.columns[col]
        if not isinstance(column, CategoricalColumn):
            raise ValueError(f"{col} is not categorical")
        return column.levels

    def kind(self, col):
        """'categorical' or 'numeric'."""
        return "categorical" if isinstance(self.columns[col], CategoricalColumn) else "numeric"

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
        if not isinstance(dd[col], NumericColumn):
            raise ValueError(f"{col} is categorical; use '{col}==<level>'")
    else:
        if not isinstance(dd[col], CategoricalColumn):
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