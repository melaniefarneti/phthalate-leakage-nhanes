"""Entry point for the leakage quantification.

leakage_experiment.py is a module of functions so the configurations can be
imported and reused; this script is what run_all.py calls. Two outputs:

  table_leakage_experiment.csv   the five configurations, one row per model
  table_dxa_leakage_contrasts.csv  paired bootstrap differences between them

The bootstrap is paired -- the same resampled participants score both models of
a contrast -- so the interval is for the DIFFERENCE in AUC and not the two AUCs
independently. A naive interval built from two separate resamplings would be far
too wide and would hide the one contrast that matters: phthalates added to
demographics, whose interval covers zero.

Run from the repository root after src/build_design_table.py:
    python src/run_leakage.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import leakage_experiment as LX
from leakage_experiment import SEED, run

N_BOOT = 2000


def main():
    dxa = pd.read_csv("data/derived/model_table_dxa.csv.gz")
    y = (dxa.BMXBMI >= 30).astype(int).values

    res, oof = run(dxa)
    res.to_csv("results/table_leakage_experiment.csv", index=False)

    rng = np.random.default_rng(SEED)
    idx = np.arange(len(y))

    def boot_delta(p_hi, p_lo, n_boot=N_BOOT):
        """Paired bootstrap of the AUC difference: one resample scores both."""
        d = []
        for _ in range(n_boot):
            s = rng.choice(idx, len(idx), replace=True)
            if y[s].min() == y[s].max():          # degenerate resample
                continue
            d.append(roc_auc_score(y[s], p_hi[s]) - roc_auc_score(y[s], p_lo[s]))
        d = np.array(d)
        return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)

    contrasts = [("body-composition added (tautology)", "A_leak", "B_noleak"),
                 ("phthalates added to demographics", "B_noleak", "C_demoonly"),
                 ("real vs permuted phthalates", "B_noleak", "E_permuted")]
    rows = []
    for model in ["logistic", "gbm"]:
        for label, hi_cfg, lo_cfg in contrasts:
            hi, lo = oof[(hi_cfg, model)], oof[(lo_cfg, model)]
            delta, ci_lo, ci_hi = boot_delta(hi, lo)
            rows.append({"model": model, "contrast": label,
                         "auc_hi": roc_auc_score(y, hi), "auc_lo": roc_auc_score(y, lo),
                         "delta_auc": delta, "ci_lo": ci_lo, "ci_hi": ci_hi,
                         "excludes_zero": bool(ci_lo > 0 or ci_hi < 0)})
    out = pd.DataFrame(rows).round(4)
    out.to_csv("results/table_dxa_leakage_contrasts.csv", index=False)

    print(f"[run_leakage] n = {len(dxa):,} with DXA body composition")
    print(res.round(4).to_string(index=False))
    print()
    print(out.to_string(index=False))
    assert set(LX.LEAK) <= set(dxa.columns), "body-composition block must be present"


if __name__ == "__main__":
    main()
