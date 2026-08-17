"""Export the two derived tables every downstream stage reads.

  data/derived/analytic_table_main.csv.gz
      Adults (20+) with at least one real phthalate measurement and a measured
      BMI. No imputation of the exposure block. Feeds the unweighted
      machine-learning stages (leakage_experiment.py, final_models.py).

  data/derived/design_table.csv.gz
      Every participant carrying a non-zero urinary-subsample weight, with the
      NHANES design variables (SDMVSTRA, SDMVPSU) and a pooled weight
      WT_SUBSAMPLE / n_cycles. Membership flags in_main / in_sens mark the
      analytic samples as SUBSETS of the design, so variance estimation keeps
      the full stratum/PSU structure instead of subsetting the design object.
      Feeds weighted_models.R.

  data/derived/model_table_dxa.csv.gz
      The subset that also has DXA body composition, with the body-composition
      block kept alongside the exposures. This is the only table where the
      leakage variables are present at all, and it is what leakage_experiment.py
      reads -- the point of that stage is to measure what those variables do.

Run from the repository root after the raw .xpt files are in place:
    python src/build_design_table.py
"""
import os

import numpy as np
import pandas as pd

from etl_corrected import CYCLES, LEAKAGE, PH5, PH7, add_derived, analytic_sample, build

OUT = "data/derived"

# low-amount-of-detection flag per metabolite; NHANES codes 0 = at or above LOD
LOD_FLAG = {"URXMEP": "URDMEPLC", "URXMBP": "URDMBPLC", "URXMZP": "URDMZPLC",
            "URXMHP": "URDMHPLC", "URXMNP": "URDMNPLC"}


def main():
    os.makedirs(OUT, exist_ok=True)
    raw = build()
    df = add_derived(raw)

    # ---- main analytic sample: 5 metabolites present in all 10 cycles --------
    main_tab = analytic_sample(df, metabolites=PH5, min_age=20)
    main_tab.to_csv(f"{OUT}/analytic_table_main.csv.gz", index=False, compression="gzip")

    # ---- DXA subsample: the only table carrying the body-composition block ---
    dxa_s = analytic_sample(df, metabolites=PH5, min_age=20, require_dxa=True)
    lk = [c for c in LEAKAGE if c in dxa_s.columns]
    mcols = ([c for c in ["SEQN", "cycle", "BMXBMI", "bmi_class", "RIDAGEYR", "RIAGENDR",
                          "RIDRETH1", "DMDEDUC2", "INDFMPIR", "URXUCR", "DIET_KCAL"]
              if c in dxa_s.columns]
             + PH5 + [c + "_CR" for c in PH5] + lk
             + [c for c in dxa_s.columns if c.startswith("miss_")])
    mcols = list(dict.fromkeys(mcols))
    dxa_s[mcols].to_csv(f"{OUT}/model_table_dxa.csv.gz", index=False, compression="gzip")

    # ---- above-LOD indicators, kept as floats so "flag missing" stays NaN ----
    d2 = df.copy()
    for met, flag in LOD_FLAG.items():
        d2[met + "_ABOVE"] = (np.where(d2[flag].isna(), np.nan, (d2[flag] < 0.5).astype(float))
                              if flag in d2.columns else np.nan)

    # ---- survey design table ------------------------------------------------
    dsn = df[df.WT_SUBSAMPLE.notna() & (df.WT_SUBSAMPLE > 0)].copy()
    n_cycles = dsn.cycle.nunique()
    dsn["WT_POOLED"] = dsn.WT_SUBSAMPLE / n_cycles      # pooling across cycles
    dsn["in_main"] = dsn.SEQN.isin(main_tab.SEQN).astype(int)

    # sensitivity sample: all 7 metabolites, only cycles that measured them
    sens = analytic_sample(df, metabolites=PH7, min_age=20)
    sens = sens[sens.cycle <= 2010]
    dsn["in_sens"] = dsn.SEQN.isin(sens.SEQN).astype(int)

    dsn = dsn.merge(d2[["SEQN"] + [m + "_ABOVE" for m in LOD_FLAG]], on="SEQN", how="left")

    cols = (["SEQN", "cycle", "SDMVSTRA", "SDMVPSU", "WT_SUBSAMPLE", "WT_POOLED",
             "in_main", "in_sens", "RIAGENDR", "RIDAGEYR", "RIDRETH1", "DMDEDUC2",
             "INDFMPIR", "BMXBMI", "bmi_class", "URXUCR"]
            + PH5 + [c + "_CR" for c in PH5] + [m + "_ABOVE" for m in LOD_FLAG])
    cols = [c for c in cols if c in dsn.columns]
    dsn[cols].to_csv(f"{OUT}/design_table.csv.gz", index=False, compression="gzip")

    print(f"[build_design_table] analytic_table_main: {len(main_tab):,} rows")
    print(f"[build_design_table] model_table_dxa:     {len(dxa_s):,} rows")
    print(f"[build_design_table] design_table:        {len(dsn):,} rows "
          f"({n_cycles} cycles, in_main={int(dsn.in_main.sum()):,}, "
          f"in_sens={int(dsn.in_sens.sum()):,})")
    assert len(CYCLES) == 10, "ten continuous NHANES cycles, 1999-2000 through 2017-2018"
    assert set(LEAKAGE) - set(df.columns) == set(), "body-composition block must be loaded"


if __name__ == "__main__":
    main()
