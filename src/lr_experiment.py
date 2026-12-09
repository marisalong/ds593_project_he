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

import tenseal as ts  # noqa: E402
from phe import paillier  # noqa: E402

import schema as sch  # noqa: E402
from backends import PaillierPackedBackend, decode  # noqa: E402
from benchmark import VARIANTS as HE_CONFIGS, ct_nbytes, package_nbytes  # noqa: E402
from collaborator import Collaborator  # noqa: E402
from ingestor import download_and_clean_ascincome  # noqa: E402
from metrics import Measure  # noqa: E402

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
#   ct_mult   - ciphertext x ciphertext: CKKS only (variant A); in B / Paillier (C, D) the
#               owner precomputes the product and encrypts it as an extra term
#   compare   - threshold: impossible on ciphertexts in all variants; owner precomputes
#
# "collab" = collaborator computes it on ciphertexts, "owner" = owner precomputes it
OP_SUPPORT = {
    #              A (CKKS mult)  B (CKKS sum-only)  C (Paillier)  D (Paillier packed)
    "linear":     ("collab",      "collab",          "collab",     "collab"),
    "ct_mult":    ("collab",      "owner",           "owner",      "owner"),
    "compare":    ("owner",       "owner",           "owner",      "owner"),
}
VARIANTS = ("A", "B", "paillier", "paillier_packed")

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
FEATURE_BY_NAME = {f.name: f for f in FEATURES}

# How the collaborator computes each feature on ciphertexts (when OP_SUPPORT says "collab").
# c: encrypted base terms, f: features computed so far, o: scheme ops (_CKKSOps / _PaillierOps).
# Order matters: SCHL / bachelor_plus are computed before the products that reuse them.
HE_RECIPES = {
    "SCHL": lambda c, f, o: o.add_all([o.mul_plain(c[t], k) for k, t in enumerate(SCHL_TERMS, 1)]),
    "bachelor_plus": lambda c, f, o: o.add_all([c[t] for t in BACHELOR_TERMS]),
    "employed": lambda c, f, o: o.add_plain(o.mul_plain(c["COW==0"], -1), 1),
    "AGEP^2": lambda c, f, o: o.mul(c["AGEP"], c["AGEP"]),
    "WKHP^2": lambda c, f, o: o.mul(c["WKHP"], c["WKHP"]),
    "AGEP*WKHP": lambda c, f, o: o.mul(c["AGEP"], c["WKHP"]),
    "SCHL*WKHP": lambda c, f, o: o.mul(f["SCHL"], c["WKHP"]),
    "bachelor_plus*WKHP": lambda c, f, o: o.mul(f["bachelor_plus"], c["WKHP"]),
}


def owner_terms(variant):
    """Terms the data owner encodes and encrypts for a given variant."""
    col = VARIANTS.index(variant)
    terms = []
    for f in FEATURES:
        new = [f.name] if OP_SUPPORT[f.op][col] == "owner" else list(f.terms)
        terms += [t for t in new if t not in terms]
    return terms


def computed_by(variant):
    """{feature name: "collab" | "owner"} for a variant."""
    col = VARIANTS.index(variant)
    return {f.name: OP_SUPPORT[f.op][col] for f in FEATURES}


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
        a, b, p, pp = OP_SUPPORT[f.op]
        rows.append({"feature": f.name, "he_op": f.op, "recipe": f.recipe,
                     "variant_A": a, "variant_B": b, "paillier": p, "paillier_packed": pp,
                     "note": f.note})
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


""" Step 2: compute the features under HE """
# Row-level, unlike the aggregate queries in collaborator.py: the collaborator returns one
# encrypted value per row per feature (no .sum()), and the owner decrypts whole columns.
#   owner         encrypts owner_terms(variant)            -> package
#   collaborator  computes features with HE_RECIPES        -> encrypted feature table
#   owner         decrypts the table, trains the LR on it

def owner_values(df, term):
    """Plaintext column for a term the owner encrypts: an owner-computed feature or a base term."""
    if term in FEATURE_BY_NAME:
        return FEATURE_BY_NAME[term].fn(df)
    return sch.term_values(df, term)


class _CKKSOps:
    """Element-wise ops on CKKS columns (one packed ciphertext per `slots` rows)."""
    def __init__(self, context):
        self.context = context

    def mul(self, a, b):
        return [x * y for x, y in zip(a, b)]

    def mul_plain(self, a, k):
        return [x * float(k) for x in a]

    def add_plain(self, a, k):
        return [x + float(k) for x in a]

    def add_all(self, cols):
        total = [x.copy() for x in cols[0]]
        for col in cols[1:]:
            for x, y in zip(total, col):
                x += y
        return total

    @staticmethod
    def dump(a):
        return [x.serialize() for x in a]


class _PaillierOps:
    """Element-wise ops on Paillier columns (one ciphertext per row, fixed-point encoded)."""
    def __init__(self, public_key, decimals):
        self.public_key = public_key
        self.scale = 10 ** decimals

    def mul(self, a, b):
        raise TypeError("Paillier cannot multiply two ciphertexts")

    def mul_plain(self, a, k):
        if int(k) != k:  # a float factor would change the fixed-point scale
            raise ValueError("Paillier plaintext factors must be integers")
        return [x * int(k) for x in a]

    def add_plain(self, a, k):
        return [x + round(k * self.scale) for x in a]  # constants use the column encoding

    def add_all(self, cols):
        return [sum(row[1:], row[0]) for row in zip(*cols)]

    @staticmethod
    def dump(a):
        return [(x.ciphertext(), x.exponent) for x in a]


class _PackedPaillierOps(_PaillierOps):
    """
    Variant D: each ciphertext holds `slots` rows of `slot_bits` bits (PaillierPackedBackend).
    All columns are packed the same way, so slot j of every column is the same row and the
    element-wise ops above work slot by slot (x * k scales every slot, x + y adds slot by slot).
    Only add_plain differs: the constant has to be added to every slot, not just to slot 0.
    """
    def __init__(self, public_key, decimals, slot_bits, slots):
        super().__init__(public_key, decimals)
        k = round(1 * self.scale)
        self._one = sum(k << (slot_bits * j) for j in range(slots))  # 1.0 in every slot

    def add_plain(self, a, k):
        if int(k) != k:
            raise ValueError("packed Paillier plaintext constants must be integers")
        n = self.public_key.n
        const = paillier.EncryptedNumber(  # g^m with r = 1: a plaintext, not a secret
            self.public_key, self.public_key.raw_encrypt((int(k) * self._one) % n, r_value=1), 0)
        return [x + const for x in a]


def owner_package(df, variant, backend):
    terms = owner_terms(variant)
    package = {"n_rows": len(df),
               "columns": {t: backend.encrypt_column(owner_values(df, t)) for t in terms}}
    if isinstance(backend, PaillierPackedBackend):
        # the slot layout is public: the collaborator needs it to add constants to every slot
        package["layout"] = {"slot_bits": backend.slot_bits, "slots": backend.slots}
    return package


def collaborator_features(public_context, package, variant):
    """
    Collaborator side: only the public context and the package.
    Owner-computed features are forwarded as received, so every variant returns
    the same encrypted 9-feature table.
    """
    cfg = HE_CONFIGS[variant]
    collab = Collaborator(public_context, None, cfg["backend_type"], server_dots=cfg["server_dots"])
    who = computed_by(variant)
    needed = list(dict.fromkeys(t for f in FEATURES if who[f.name] == "collab" for t in f.terms))
    cols = collab.load_columns(package, needed)
    if cfg["backend_type"] == "ckks":
        ops = _CKKSOps(collab.context)
    elif "layout" in package:
        ops = _PackedPaillierOps(collab.context, cfg["backend_kwargs"]["decimals"],
                                 **package["layout"])
    else:
        ops = _PaillierOps(collab.context, cfg["backend_kwargs"]["decimals"])

    computed, out = {}, {}
    for f in FEATURES:
        if who[f.name] == "owner":
            out[f.name] = package["columns"][f.name]
        else:
            computed[f.name] = HE_RECIPES[f.name](cols, computed, ops)
            out[f.name] = ops.dump(computed[f.name])
    return out


def owner_decrypt(backend, enc_features, n):
    """Decrypt whole feature columns (backend.decrypt only returns one value per key)."""
    out = {}
    for name, cts in enc_features.items():
        if backend.scheme == "ckks":
            vals = [v for b in cts for v in ts.ckks_vector_from(backend.context, b).decrypt()]
        elif backend.scheme == "paillier_packed":
            # one packed integer per `slots` rows; unused slots of the last one are dropped below
            vals = [decode(s, backend.decimals) for c, e in cts
                    for s in backend.unpack_slots(backend._private_key.raw_decrypt(c))]
        else:
            vals = [decode(backend._private_key.decrypt(
                        paillier.EncryptedNumber(backend.public_key, c, e)), backend.decimals)
                    for c, e in cts]
        out[name] = np.asarray(vals[:n], dtype=float)  # drop CKKS / packed-slot padding
    return pd.DataFrame(out)[FEATURE_NAMES]


def run_he_variant(df, variant, test_size, seed):
    """One variant: HE features -> LR, compared against the plaintext-feature LR on the same split."""
    cfg = HE_CONFIGS[variant]
    n = len(df)
    who = computed_by(variant)
    rec = {"variant": variant, "scheme": cfg["backend_type"], "n_rows": n,
           "n_owner_terms": len(owner_terms(variant)),
           "n_collab_features": sum(v == "collab" for v in who.values()),
           "n_owner_features": sum(v == "owner" for v in who.values())}

    def stage(name, m):
        rec[f"{name}_s"] = m.seconds
        rec[f"{name}_peak_rss_mib"] = m.peak_rss / 2 ** 20
        rec[f"{name}_mean_rss_mib"] = m.mean_rss / 2 ** 20  # mean within this stage of this run
        rec[f"{name}_peak_rss_increase_mib"] = (m.peak_rss - m.base_rss) / 2 ** 20

    with Measure("init") as m:
        backend = cfg["backend"](**cfg["backend_kwargs"])
        if backend.scheme == "ckks":
            # element-wise ops need no rotations, so the collaborator gets no Galois keys
            public_context = backend.context.serialize(save_secret_key=False, save_galois_keys=False)
        else:
            public_context = backend.public_context()
    stage("init", m)
    rec["public_context_bytes"] = len(public_context)

    with Measure("encrypt") as m:
        package = owner_package(df, variant, backend)
    stage("encrypt", m)
    rec["input_ct_bytes"] = package_nbytes(package)
    rec["plain_bytes"] = len(package["columns"]) * n * 8

    with Measure("compute") as m:
        enc_features = collaborator_features(public_context, package, variant)
    stage("compute", m)
    rec["output_ct_bytes"] = sum(ct_nbytes(ct) for cts in enc_features.values() for ct in cts)

    with Measure("decrypt") as m:
        X_he = owner_decrypt(backend, enc_features, n)
    stage("decrypt", m)

    X_plain = build_features(df, FEATURE_NAMES).reset_index(drop=True)
    y = df[TARGET].to_numpy()
    tr, te = train_test_split(np.arange(n), test_size=test_size, random_state=seed, stratify=y)
    ref = fit_lr(X_plain.iloc[tr], y[tr], seed)
    with Measure("train") as m:
        he_model = fit_lr(X_he.iloc[tr], y[tr], seed)
    stage("train", m)
    rec.update(compare_models(ref, he_model, X_plain.iloc[te], X_he.iloc[te], y[te]))

    feat_err = (X_he - X_plain).abs().max().rename("max_abs_err").to_frame()
    feat_err.insert(0, "computed_by", [who[f] for f in feat_err.index])
    feat_err.insert(0, "variant", variant)
    return rec, feat_err.rename_axis("feature").reset_index()


def run_he(df, variants, paillier_n, test_size, seed):
    records, errs = [], []
    for v in variants:
        d = df
        cap = paillier_n if v == "paillier" else None
        if cap and len(d) > cap:
            d = d.sample(n=cap, random_state=seed).reset_index(drop=True)
        print(f"\n[{v}] {HE_CONFIGS[v]['description']}  ({len(d):,} rows)", flush=True)
        rec, err = run_he_variant(d, v, test_size, seed)
        print(f"  encrypt {rec['encrypt_s']:.1f}s  compute {rec['compute_s']:.1f}s  "
              f"decrypt {rec['decrypt_s']:.1f}s  | acc ref {rec['ref_accuracy']:.4f} "
              f"he {rec['he_accuracy']:.4f}  agreement {rec['prediction_agreement']:.4f}  "
              f"max feature err {rec['max_feature_abs_err']:.2e}", flush=True)
        records.append(rec)
        errs.append(err)
    return pd.DataFrame(records), pd.concat(errs, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="LR for income > $50k on derived features: "
                                                 "plaintext baseline (default) or HE features (--he).")
    parser.add_argument("--n", type=int, default=None, help="subsample rows (default: all)")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "results"))
    parser.add_argument("--he", action="store_true",
                        help="step 2: compute the features under HE and compare to plaintext")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--paillier-n", type=int, default=HE_CONFIGS["paillier"]["max_rows"],
                        help="row cap for Paillier (one ciphertext per row per term: slow)")
    args = parser.parse_args()

    df = load_data()
    if args.n:
        df = df.sample(n=args.n, random_state=args.seed).reset_index(drop=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.he:
        results, errs = run_he(df, args.variants, args.paillier_n, args.test_size, args.seed)
        cols = ["variant", "n_rows", "ref_accuracy", "he_accuracy", "ref_auc", "he_auc",
                "prediction_agreement", "max_prob_diff", "max_feature_abs_err",
                "encrypt_s", "compute_s", "decrypt_s", "input_ct_bytes", "output_ct_bytes"]
        print("\nHE-derived features vs plaintext features")
        print(results[cols].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        print("\nMax abs error per feature")
        print(errs.pivot(index="feature", columns="variant", values="max_abs_err")
                  .loc[FEATURE_NAMES].to_string(float_format=lambda x: f"{x:.2e}"))
        results.to_csv(out_dir / f"lr_he_{stamp}.csv", index=False)
        errs.to_csv(out_dir / f"lr_he_{stamp}_feature_err.csv", index=False)
        print(f"\nWrote results/lr_he_{stamp}.csv and lr_he_{stamp}_feature_err.csv")
        return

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

    results.to_csv(out_dir / f"lr_plain_{stamp}.csv", index=False)
    coefs.to_csv(out_dir / f"lr_plain_{stamp}_coefs.csv")
    spec.to_csv(out_dir / f"lr_feature_spec_{stamp}.csv", index=False)
    print(f"\nWrote results/lr_plain_{stamp}.csv, _coefs.csv and lr_feature_spec_{stamp}.csv")


if __name__ == "__main__":
    main()
