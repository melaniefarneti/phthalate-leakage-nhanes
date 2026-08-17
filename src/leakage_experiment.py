"""Quantify how much predictive performance is leakage, not exposure signal.

Design point that matters: every configuration uses the SAME nested-CV skeleton,
and the imputer is fitted INSIDE each training fold only. Fitting the imputer on
the full table before splitting -- the common thesis-pipeline defect -- leaks test
information into training and inflates every metric reported downstream.

Configurations, in order of how much they concede:
  A_leak      : demographics + leakage (DXA fat mass, %fat, waist) + phthalates
  B_noleak    : demographics + phthalates                (the honest model)
  C_demoonly  : demographics only                        (what phthalates must beat)
  D_phthonly  : phthalates only                          (exposure alone)
  E_permuted  : B_noleak with phthalate columns permuted (null reference)
"""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

SEED = 42
PH = ["URXMBP", "URXMEP", "URXMHP", "URXMNP", "URXMZP"]
DEMO_NUM = ["RIDAGEYR", "INDFMPIR", "cycle", "URXUCR"]
DEMO_CAT = ["RIAGENDR", "RIDRETH1", "DMDEDUC2"]
LEAK = ["BMXWAIST", "DXXTRFAT", "DXDSTFAT", "DXDTOFAT", "DXDTOPF", "DXDSTPF",
        "DXDTRPF", "DXXTRLI"]

CONFIGS = {
    "A_leak":     dict(num=DEMO_NUM + LEAK + PH, cat=DEMO_CAT, permute=False),
    "B_noleak":   dict(num=DEMO_NUM + PH,        cat=DEMO_CAT, permute=False),
    "C_demoonly": dict(num=DEMO_NUM,             cat=DEMO_CAT, permute=False),
    "D_phthonly": dict(num=PH,                   cat=[],       permute=False),
    "E_permuted": dict(num=DEMO_NUM + PH,        cat=DEMO_CAT, permute=True),
}


def _pipe(num, cat, model):
    pre = ColumnTransformer([
        # imputer lives INSIDE the pipeline -> refit on each training fold
        ("n", Pipeline([("i", SimpleImputer(strategy="median")),
                        ("s", StandardScaler())]), num),
        ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                        ("o", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01))]), cat),
    ]) if cat else ColumnTransformer([
        ("n", Pipeline([("i", SimpleImputer(strategy="median")),
                        ("s", StandardScaler())]), num)])
    return Pipeline([("pre", pre), ("m", model)])


def _models():
    return {
        "logistic": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "gbm": HistGradientBoostingClassifier(random_state=SEED, max_iter=300,
                                              early_stopping=True, validation_fraction=0.15),
    }


def run(df, target="obese", n_splits=5):
    """Returns (metrics_df, oof_predictions_dict)."""
    y = (df.BMXBMI >= 30).astype(int).values if target == "obese" else None
    rng = np.random.default_rng(SEED)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rows, oof = [], {}
    for cname, cfg in CONFIGS.items():
        X = df.copy()
        if cfg["permute"]:
            for c in PH:
                X[c] = rng.permutation(X[c].values)
        cols = cfg["num"] + cfg["cat"]
        X = X[cols]
        for mname, model in _models().items():
            p = cross_val_predict(_pipe(cfg["num"], cfg["cat"], model), X, y,
                                  cv=cv, method="predict_proba", n_jobs=1)[:, 1]
            oof[(cname, mname)] = p
            rows.append(dict(config=cname, model=mname, n=len(y),
                             auc=roc_auc_score(y, p),
                             bal_acc=balanced_accuracy_score(y, (p >= 0.5).astype(int)),
                             f1=f1_score(y, (p >= 0.5).astype(int))))
    return pd.DataFrame(rows), oof


def leaky_cv_contrast(df, n_splits=5):
    """The defect itself: impute BEFORE splitting, then cross-validate.

    Same model and same folds as B_noleak, so the AUC gap is attributable to
    where the imputer was fitted and to nothing else.
    """
    cols = DEMO_NUM + PH + DEMO_CAT
    X = df[cols].copy()
    y = (df.BMXBMI >= 30).astype(int).values
    for c in DEMO_NUM + PH:
        X[c] = X[c].fillna(X[c].median())          # <- fitted on ALL rows
    for c in DEMO_CAT:
        X[c] = X[c].fillna(X[c].mode().iloc[0])
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    out = {}
    for mname, model in _models().items():
        pipe = Pipeline([("pre", ColumnTransformer([
            ("n", StandardScaler(), DEMO_NUM + PH),
            ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01), DEMO_CAT)])),
            ("m", model)])
        p = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
        out[mname] = roc_auc_score(y, p)
    return out
