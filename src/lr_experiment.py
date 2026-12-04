import argparse
import contextlib
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from ingestor import download_and_clean_ascincome  # noqa: E402

TARGET = "INCOME_BRACKET"
CATEGORICAL = ["COW", "SCHL", "MAR", "SEX", "RAC1P"]
NUMERIC = ["AGEP", "WKHP"]


""" HE operation each feature needs """
# What the computation looks like on encrypted columns, from cheapest to hardest:
#   identity    - encrypt the column as is
#   indicator   - 0/1 column for one category level; owner encodes before encryption
#                 (same as the existing "COL==level" terms in schema.py)
#   scalar      - ciphertext x plaintext constant (+ constant): OK in CKKS and Paillier
#   ct_mult     - ciphertext x ciphertext: CKKS only (variant A); for additive-only
#                 schemes (B / Paillier) the owner must precompute it
#   compare     - threshold / comparison: not possible in CKKS or Paillier;
#                 owner must precompute before encryption
OP_SUPPORT = {
    #              A (CKKS mult)  B (CKKS sum-only)  Paillier
    "identity":   ("yes",         "yes",             "yes"),
    "indicator":  ("owner",       "owner",           "owner"),
    "scalar":     ("yes",         "yes",             "yes"),
    "ct_mult":    ("yes",         "owner",           "owner"),
    "compare":    ("owner",       "owner",           "owner"),
}


@dataclass(frozen=True)
class Feature:
    name: str
    inputs: tuple
    op: str            # key of OP_SUPPORT
    fn: Callable       # df -> np.ndarray (plaintext definition)
    note: str = ""


def _ind(col, lvl):
    return lambda d: (d[col] == lvl).astype(float).to_numpy()


def _onehot(col, levels, drop_first=True, prefix_note=""):
    lv = list(levels)[1:] if drop_first else list(levels)
    return [Feature(f"{col}=={l}", (col,), "indicator", _ind(col, l), prefix_note) for l in lv]


FEATURES = [
    # --- numeric, as is ---
    Feature("AGEP", ("AGEP",), "identity", lambda d: d["AGEP"].to_numpy(float), "age"),
    Feature("WKHP", ("WKHP",), "identity", lambda d: d["WKHP"].to_numpy(float),
            "usual hours worked per week (0 = did not work)"),
    Feature("SCHL", ("SCHL",), "identity", lambda d: d["SCHL"].to_numpy(float),
            "educational attainment as an ordinal (1-24)"),
    # --- within-individual combinations ---
    Feature("AGEP^2", ("AGEP",), "ct_mult", lambda d: d["AGEP"].to_numpy(float) ** 2,
            "income rises then falls with age"),
    Feature("WKHP^2", ("WKHP",), "ct_mult", lambda d: d["WKHP"].to_numpy(float) ** 2),
    Feature("AGEP*WKHP", ("AGEP", "WKHP"), "ct_mult",
            lambda d: d["AGEP"].to_numpy(float) * d["WKHP"].to_numpy(float),
            "experience x hours"),
    Feature("SCHL*WKHP", ("SCHL", "WKHP"), "ct_mult",
            lambda d: d["SCHL"].to_numpy(float) * d["WKHP"].to_numpy(float),
            "education x hours"),
    Feature("full_time", ("WKHP",), "compare", lambda d: (d["WKHP"] >= 35).astype(float).to_numpy(),
            "WKHP >= 35"),
    Feature("bachelor_plus", ("SCHL",), "compare",
            lambda d: (d["SCHL"] >= 21).astype(float).to_numpy(), "SCHL >= 21 (bachelor's or higher)"),
    Feature("bachelor_plus*WKHP", ("SCHL", "WKHP"), "ct_mult",
            lambda d: ((d["SCHL"] >= 21) * d["WKHP"]).astype(float).to_numpy(),
            "indicator (owner) x encrypted hours"),
    Feature("employed", ("COW",), "compare", lambda d: (d["COW"] > 0).astype(float).to_numpy(),
            "has a class of worker (COW != 0)"),
    # --- categorical one-hots (first level dropped) ---
    *_onehot("SEX", [1, 2]),
    *_onehot("MAR", [1, 2, 3, 4, 5]),
    *_onehot("COW", range(0, 10)),
    *_onehot("RAC1P", range(1, 10)),
]

FEATURE_SETS = {
    # columns as is (+ one-hots): what you'd get with no feature engineering
    "basic": ["AGEP", "WKHP", "SCHL"]
             + [f.name for f in FEATURES if f.op == "indicator"],
    # + within-individual combinations
    "engineered": [f.name for f in FEATURES],
}


""" Data """

def load_data(states=("MA",), year=2018, min_age=18):
    with contextlib.chdir(REPO_ROOT):
        df = download_and_clean_ascincome(states=list(states), year=year, horizon="1-Year",
                                          features="all", min_age=min_age,
                                          weighted_columns=False, download=False, info=False)
    df = df.rename(columns={"income_over_50k": TARGET})
    df = df[NUMERIC + CATEGORICAL + [TARGET]].copy()
    # ingestor fills missing with 0 and leaves these as float; make categoricals int
    df[CATEGORICAL] = df[CATEGORICAL].astype(int)
    return df.reset_index(drop=True)


def build_features(df, names):
    by_name = {f.name: f for f in FEATURES}
    return pd.DataFrame({n: by_name[n].fn(df) for n in names}, index=df.index)


def feature_spec():
    """Table of features and which HE operation each needs, per variant."""
    rows = []
    for f in FEATURES:
        a, b, p = OP_SUPPORT[f.op]
        rows.append({"feature": f.name, "inputs": "+".join(f.inputs), "he_op": f.op,
                     "variant_A": a, "variant_B": b, "paillier": p, "note": f.note})
    return pd.DataFrame(rows)


""" Model """

def fit_lr(X_train, y_train, seed=0):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
    return model.fit(X_train, y_train)


def evaluate(model, X_test, y_test):
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y_test, pred), "auc": roc_auc_score(y_test, prob),
            "f1": f1_score(y_test, pred), "log_loss": log_loss(y_test, prob)}, pred, prob


def compare_models(ref, other, X_test_ref, X_test_other, y_test):
    """
    Compare a model trained on plaintext features (ref) against one trained on
    HE-derived features (other). Used in step 2.
    """
    m_ref, pred_ref, prob_ref = evaluate(ref, X_test_ref, y_test)
    m_oth, pred_oth, prob_oth = evaluate(other, X_test_other, y_test)
    return {
        **{f"ref_{k}": v for k, v in m_ref.items()},
        **{f"he_{k}": v for k, v in m_oth.items()},
        "prediction_agreement": float((pred_ref == pred_oth).mean()),
        "max_prob_diff": float(np.abs(prob_ref - prob_oth).max()),
        "max_feature_abs_err": float(np.abs(X_test_ref.to_numpy() - X_test_other.to_numpy()).max()),
    }


def main():
    parser = argparse.ArgumentParser(description="Plaintext LR baseline for income > $50k.")
    parser.add_argument("--n", type=int, default=None, help="subsample rows (default: all)")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "results"))
    args = parser.parse_args()

    df = load_data()
    if args.n:
        df = df.sample(n=args.n, random_state=args.seed).reset_index(drop=True)
    train, test = train_test_split(df, test_size=args.test_size, random_state=args.seed,
                                   stratify=df[TARGET])
    y_train, y_test = train[TARGET].to_numpy(), test[TARGET].to_numpy()
    print(f"rows: {len(df):,}  train: {len(train):,}  test: {len(test):,}  "
          f"positive rate: {df[TARGET].mean():.3f}")

    results = [{"feature_set": "majority_class", "n_features": 0,
                "accuracy": max(y_test.mean(), 1 - y_test.mean()), "auc": 0.5}]
    coefs = []
    for set_name, names in FEATURE_SETS.items():
        model = fit_lr(build_features(train, names), y_train, args.seed)
        metrics, _, _ = evaluate(model, build_features(test, names), y_test)
        results.append({"feature_set": set_name, "n_features": len(names), **metrics})
        lr = model[-1]
        coefs.append(pd.Series(lr.coef_[0], index=names, name=set_name))

    results = pd.DataFrame(results)
    spec = feature_spec()
    coefs = pd.concat(coefs, axis=1)

    print("\nPlaintext LR (target: income > $50k)")
    print(results.round(4).to_string(index=False))
    print("\nFeatures and the HE operation they need")
    print(spec.to_string(index=False))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results.to_csv(out_dir / f"lr_plain_{stamp}.csv", index=False)
    coefs.to_csv(out_dir / f"lr_plain_{stamp}_coefs.csv")
    spec.to_csv(out_dir / f"lr_feature_spec_{stamp}.csv", index=False)
    print(f"\nWrote results/lr_plain_{stamp}.csv, _coefs.csv and lr_feature_spec_{stamp}.csv")


if __name__ == "__main__":
    main()
