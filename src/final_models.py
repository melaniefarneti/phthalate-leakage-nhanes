"""Honest predictive ceiling for phthalates, after the corrections.

Five nested specifications, each cross-validated with the same folds so the
differences are attributable to the feature set and to nothing else. The
imputer sits INSIDE the pipeline, so it is refitted on every training fold --
the defect this paper documents is fitting it once on the full table.

The comparison that carries the argument is "Demographics only" against
"Demographics + phthalates": whatever the exposures add beyond age, sex,
race/ethnicity, education and income-to-poverty is the real increment.

Run from the repository root after src/build_design_table.py:
    python src/final_models.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
PH5 = ["URXMEP", "URXMBP", "URXMZP", "URXMHP", "URXMNP"]
PH5CR = [c + "_CR" for c in PH5]
DEMO = ["RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2", "INDFMPIR"]


def main():
    main_tab = pd.read_csv("data/derived/analytic_table_main.csv.gz")

    # complete exposure block: all five metabolites, no imputation of exposure
    d = main_tab.dropna(subset=PH5).copy()
    d["y"] = (d.BMXBMI >= 30).astype(int)
    for c in PH5 + PH5CR:
        d["log_" + c] = np.log(d[c].clip(lower=0.1))     # clip at half the lowest LOD
    log5, log5cr = ["log_" + c for c in PH5], ["log_" + c for c in PH5CR]
    y = d.y.values

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    def auc(cols, model):
        pipe = Pipeline([("i", SimpleImputer(strategy="median")),
                         ("s", StandardScaler()), ("m", model)])
        p = cross_val_predict(pipe, d[cols], y, cv=cv, method="predict_proba", n_jobs=1)
        return roc_auc_score(y, p[:, 1])

    specs = {
        "Phthalates only (raw)": log5,
        "Phthalates only (creatinine-corrected)": log5cr,
        "Demographics only": DEMO,
        "Demographics + phthalates": DEMO + log5cr,
        "Demographics + phthalates + creatinine": DEMO + log5cr + ["URXUCR"],
    }
    rows = []
    for name, cols in specs.items():
        rows.append({"model": name, "n_features": len(cols),
                     "auc_logistic": round(auc(cols, LogisticRegression(max_iter=2000)), 4),
                     "auc_gbm": round(auc(cols, HistGradientBoostingClassifier(random_state=SEED)), 4)})
    out = pd.DataFrame(rows)
    out.to_csv("results/table_final_corrected_models.csv", index=False)
    print(f"[final_models] n = {len(d):,} with a complete exposure block")
    print(out.to_string(index=False))

    # ---- paired bootstrap contrasts, and the permuted-exposure null ---------
    # The permuted null is the honest reference for "do the exposures carry
    # information": it keeps the demographic block and the marginal exposure
    # distribution intact and destroys only the participant-to-exposure link.
    # Comparing against phthalates-alone instead would answer a different and
    # much easier question.
    def oof(cols, model):
        pipe = Pipeline([("i", SimpleImputer(strategy="median")),
                         ("s", StandardScaler()), ("m", model)])
        return cross_val_predict(pipe, d[cols], y, cv=cv,
                                 method="predict_proba", n_jobs=1)[:, 1]

    gbm = lambda: HistGradientBoostingClassifier(random_state=SEED)
    p_demo = oof(DEMO, gbm())
    p_both = oof(DEMO + log5cr, gbm())
    p_ph = oof(log5cr, gbm())

    rng = np.random.default_rng(SEED)
    d_perm = d.copy()
    perm = rng.permutation(len(d))
    for c in log5cr:
        d_perm[c] = d[c].values[perm]
    pipe = Pipeline([("i", SimpleImputer(strategy="median")),
                     ("s", StandardScaler()), ("m", gbm())])
    p_perm = cross_val_predict(pipe, d_perm[DEMO + log5cr], y, cv=cv,
                               method="predict_proba", n_jobs=1)[:, 1]

    def boot_delta(p_hi, p_lo, n_boot=2000):
        """Paired bootstrap: one resample of participants scores both models."""
        ds = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            if y[i].sum() in (0, len(i)):
                continue
            ds.append(roc_auc_score(y[i], p_hi[i]) - roc_auc_score(y[i], p_lo[i]))
        ds = np.array(ds)
        return ds.mean(), np.percentile(ds, 2.5), np.percentile(ds, 97.5)

    # auc_hi / auc_lo carry each arm's own AUC, so the permuted-null bar in
    # Figure 4b reads its height from here rather than from a hard-coded number.
    crows = []
    for label, hi, lo in [("Phthalates add to demographics", p_both, p_demo),
                          ("Real vs permuted phthalates", p_both, p_perm),
                          ("Phthalates alone vs chance-equivalent demo", p_ph, p_demo)]:
        delta, ci_lo, ci_hi = boot_delta(hi, lo)
        crows.append({"comparison": label,
                      "auc_hi": roc_auc_score(y, hi), "auc_lo": roc_auc_score(y, lo),
                      "delta_auc": delta, "ci_lo": ci_lo, "ci_hi": ci_hi,
                      "excludes_zero": bool(ci_lo > 0 or ci_hi < 0)})
    cout = pd.DataFrame(crows).round(4)
    cout.to_csv("results/table_final_bootstrap_contrasts.csv", index=False)
    print()
    print(cout.to_string(index=False))


if __name__ == "__main__":
    main()
