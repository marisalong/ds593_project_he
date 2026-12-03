"""
terms.py

Allows the collaborator to select a column or indicator 
instead of hardcoding
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class Column:
    """
    holds the data kind (numerical/categorical), 
    levels (for categorical only),
    and then min/max (for numeric only)
    """
    kind: str
    levels: tuple = ()
    bounds: Optional[tuple] = None 

class DataDictionary:
    """
    for each column, understand the kind, level/bounds
    """
    def __init__(self, columns):
        self.columns = dict(columns)

    def kind(self, col):
        return self.columns[col].kind

    def levels(self, col):
        return self.columns[col].levels

    def all_terms(self):
        terms = []
        for name, c in self.columns.items():
            if c.kind == "numeric":
                terms.append(name)
            else:
                terms += [f"{name}=={lvl}" for lvl in c.levels]
        return terms

# placeholder for now, there should be a data dictionary describing 
# everything that the dataset has to offer 
# TODO: can we autogen it so that it isn't so bound?
ACS_DICTIONARY = DataDictionary({
    "AGEP": Column("numeric", bounds=(0, 99)),
    "WKHP": Column("numeric", bounds=(0, 99)),
    "PINCP": Column("numeric", bounds=(-20_000, 2_000_000)),
    "INCOME_BRACKET": Column("categorical", levels=(0, 1)),
    "SEX": Column("categorical", levels=(1, 2)),
    "MAR": Column("categorical", levels=(1, 2, 3, 4, 5)),
})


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