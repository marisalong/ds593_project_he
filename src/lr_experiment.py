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
CATEGORICAL = ["COW", "SCHL"]
NUMERIC = ["AGEP", "WKHP"]


""" Who computes each feature """
# The LR only uses derived row-level features (no raw columns), so the downstream
# result measures whether features computed under HE are still useful.
# The data owner only encodes + encrypts base terms; the collaborator derives as
# many features as possible on ciphertexts.
#
# Op kinds, cheapest to hardest:
#   linear    - sums of ciphertexts, ciphertext x plaintext constant, constant +/- ciphertext
#               (works in CKKS and Paillier)
#   ct_mult   - ciphertext x ciphertext: CKKS only (variant A); in B / Paillier the
#               owner precomputes the product and encrypts it as an extra term
#   compare   - threshold: impossible on ciphertexts in all variants; owner precomputes
#
# "collab" = collaborator computes it on ciphertexts, "owner" = owner precomputes it
OP_SUPPORT = {
    #              A (CKKS mult)  B (CKKS sum-only)  Paillier
    "linear":     ("collab",      "collab",          "collab"),
    "ct_mult":    ("collab",      "owner",           "owner"),
    "compare":    ("owner",       "owner",           "owner"),
}
VARIANTS = ("A", "B", "paillier")

SCHL_TERMS = tuple(f"SCHL=={k}" for k in range(1, 25))
BACHELOR_LEVELS = range(21, 25)
BACHELOR_TERMS = tuple(f"SCHL=={k}" for k in BACHELOR_LEVELS)

# recipes in term notation, as the collaborator would compute them
SCHL_RECIPE = "sum_k k*[SCHL==k], k=1..24"
BACHELOR_RECIPE = "[SCHL==21] + [SCHL==22] + [SCHL==23] + [SCHL==24]"


@dataclass(frozen=True)
class Feature:
    name: str
    op: str            # key of OP_SUPPORT
    recipe: str        # how it is built from encrypted base terms
    terms: tuple       # encrypted base terms the collaborator needs to compute it
    fn: Callable       # df -> np.ndarray (plaintext definition)
    note: str = ""


def _num(col):
    return lambda d: d[col].to_numpy(float)


def _bachelor(d):
    return d["SCHL"].isin(BACHELOR_LEVELS).astype(float).to_numpy()


FEATURES = [
    # --- additions / scalar ops only (collaborator, all variants) ---
    Feature("SCHL", "linear", SCHL_RECIPE, SCHL_TERMS, _num("SCHL"),
            "education as an ordinal (1-24), rebuilt from the SCHL one-hots"),
    Feature("bachelor_plus", "linear", BACHELOR_RECIPE, BACHELOR_TERMS, _bachelor,
            "bachelor's degree or higher"),
    Feature("employed", "linear", "1 - [COW==0]", ("COW==0",),
            lambda d: (d["COW"] != 0).astype(float).to_numpy(), "has a class of worker"),
    # --- ciphertext x ciphertext (collaborator in A, owner in B / Paillier) ---
    Feature("AGEP^2", "ct_mult", "AGEP * AGEP", ("AGEP",),
            lambda d: d["AGEP"].to_numpy(float) ** 2, "income rises then falls with age"),
    Feature("WKHP^2", "ct_mult", "WKHP * WKHP", ("WKHP",),
            lambda d: d["WKHP"].to_numpy(float) ** 2),
    Feature("AGEP*WKHP", "ct_mult", "AGEP * WKHP", ("AGEP", "WKHP"),
            lambda d: d["AGEP"].to_numpy(float) * d["WKHP"].to_numpy(float), "experience x hours"),
    Feature("SCHL*WKHP", "ct_mult", "SCHL * WKHP  (SCHL as above)", SCHL_TERMS + ("WKHP",),
            lambda d: d["SCHL"].to_numpy(float) * d["WKHP"].to_numpy(float), "education x hours"),
    Feature("bachelor_plus*WKHP", "ct_mult", "bachelor_plus * WKHP  (bachelor_plus as above)",
            BACHELOR_TERMS + ("WKHP",),
            lambda d: _bachelor(d) * d["WKHP"].to_numpy(float), "degree x hours"),
    # --- needs a comparison: owner only, in every variant ---
    Feature("full_time", "compare", "owner encrypts [WKHP >= 35]", (),
            lambda d: (d["WKHP"] >= 35).astype(float).to_numpy(),
            "WKHP >= 35; example of what HE cannot do"),
]
FEATURE_NAMES = [f.name for f in FEATURES]


def owner_terms(variant):
    """Terms the data owner encodes and encrypts for a given variant."""
    col = VARIANTS.index(variant)
    terms = []
    for f in FEATURES:
        new = [f.name] if OP_SUPPORT[f.op][col] == "owner" else list(f.terms)
        terms += [t for t in new if t not in terms]
    return terms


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
        rows.append({"feature": f.name, "he_op": f.op, "recipe": f.recipe,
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
    model = fit_lr(build_features(train, FEATURE_NAMES), y_train, args.seed)
    metrics, _, _ = evaluate(model, build_features(test, FEATURE_NAMES), y_test)
    results.append({"feature_set": "derived", "n_features": len(FEATURE_NAMES), **metrics})
    coefs = pd.Series(model[-1].coef_[0], index=FEATURE_NAMES, name="coef")

    results = pd.DataFrame(results)
    spec = feature_spec()

    print("\nPlaintext LR on derived features (target: income > $50k)")
    print(results.round(4).to_string(index=False))
    print("\nCoefficients (standardized features)")
    print(coefs.round(3).to_string())
    print("\nFeatures and the HE operation they need")
    print(spec.to_string(index=False))
    for v in VARIANTS:
        t = owner_terms(v)
        print(f"\nOwner encrypts for {v} ({len(t)} terms): {', '.join(t)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results.to_csv(out_dir / f"lr_plain_{stamp}.csv", index=False)
    coefs.to_csv(out_dir / f"lr_plain_{stamp}_coefs.csv")
    spec.to_csv(out_dir / f"lr_feature_spec_{stamp}.csv", index=False)
    print(f"\nWrote results/lr_plain_{stamp}.csv, _coefs.csv and lr_feature_spec_{stamp}.csv")


if __name__ == "__main__":
    main()
