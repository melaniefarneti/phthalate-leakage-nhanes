#!/usr/bin/env python3
"""Render every paper figure from the result tables in results/.

Each figure module exposes a ``render(...)`` function; this script supplies its
inputs by reading the CSVs the analysis stages wrote, so no figure depends on
live kernel state. Run from the repository root after run_all.py:

    python src/make_figures.py

Writes figures/fig_*.png at 300 dpi.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fig_corrected_result
import fig_exposure_trends
import fig_leakage
import fig_literature_gap
import fig_weighted_results
from figure_style import apply_figure_style, panel_letter

# Metabolite display order, shared across figures. MiNP and MBzP carry the two
# associations that survive dilution correction, so they lead.
ORDER = ["MEP", "MBP", "MBzP", "MEHP", "MiNP"]


def read(name: str) -> pd.DataFrame:
    path = RESULTS / name
    if not path.exists():
        sys.exit(f"{path} not found -- run run_all.py first.")
    return pd.read_csv(path)


def yes_share(df: pd.DataFrame, col: str) -> float:
    """Percentage of studies whose indicator column says "yes".

    The audit's indicator columns hold category strings ("yes"/"no"/"unclear"),
    not booleans -- summing them as truth values silently gives nonsense.
    """
    return 100.0 * (df[col].astype(str).str.strip().str.lower() == "yes").mean()


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    apply_figure_style()
    made = []

    # Figure 1 is a standalone script: it reads the two coverage tables from the
    # ETL directly rather than exposing a render() the way the others do.
    runpy.run_path(str(Path(__file__).resolve().parent / "fig_sample_recovery.py"),
                   run_name="__main__")
    made.append("fig_sample_recovery.png")

    # Figure 2: creatinine-standardised medians by cycle (panel a) and MEP by
    # WHO BMI class (panel b). Panel a indexes by cycle; panel b takes a dict
    # keyed by BMI class holding (median, ci_low, ci_high).
    tr = read("table_exposure_trends_by_cycle.csv").set_index("cycle")
    bmi = read("table_exposure_by_bmi_class.csv")
    ci = {r.bmi_class: (r.median_ugg, r.ci_low, r.ci_high)
          for r in bmi.itertuples()}
    class_order = list(bmi.bmi_class)
    fig_exposure_trends.render(tr, ci, class_order,
                               out=str(FIGURES / "fig_exposure_trends.png"))
    made.append("fig_exposure_trends.png")

    # Figure 3: weighted geometric means by cycle and the fully adjusted
    # odds ratios.
    gm = read("table_weighted_gm_by_cycle.csv")
    ors = read("table_weighted_odds_ratios.csv")
    creat = read("table_creatinine_model_comparison.csv")
    fig_weighted_results.render(gm, creat,
                                out=str(FIGURES / "fig_weighted_results.png"))
    made.append("fig_weighted_results.png")

    # Figure 4: panel a takes the fully adjusted odds ratios in display order;
    # panel b takes cross-validated AUCs keyed demo/both/perm.
    ors_full = (ors[ors.model == "full_with_cycle"]
                .set_index("metabolite").loc[ORDER].reset_index())
    final = read("table_final_corrected_models.csv").set_index("model")
    fc = read("table_final_bootstrap_contrasts.csv").set_index("comparison")
    # The permuted-exposure null is not a row of the nested-specification table;
    # it comes from the contrast table, where auc_lo of the permutation contrast
    # IS that model's AUC.
    perm_row = fc.loc["Real vs permuted phthalates"]
    add_row = fc.loc["Phthalates add to demographics"]
    contrasts = {
        "demo": final.loc["Demographics only", "auc_gbm"],
        "both": final.loc["Demographics + phthalates", "auc_gbm"],
        "perm": float(perm_row.auc_lo),
        "delta": float(add_row.delta_auc),
        "ci_lo": float(add_row.ci_lo),
        "ci_hi": float(add_row.ci_hi),
    }
    fig, _ = fig_corrected_result.render(ors_full, contrasts,
                                         panel_letter=panel_letter)
    fig.savefig(FIGURES / "fig_corrected_result.png", dpi=300,
                bbox_inches="tight")
    made.append("fig_corrected_result.png")

    # Figure 5: the leakage configurations, plus the imputation-circularity
    # contrast keyed imputed_gbm/measured_gbm.
    lk = read("table_leakage_experiment.csv")
    circ_df = read("table_circularity_her_sample.csv").set_index("setting")
    circ = {
        "imputed_gbm": float(circ_df.loc["obesity, imputed exposure alone", "gbm"]),
        "measured_gbm": float(circ_df.loc["obesity, measured exposure alone", "gbm"]),
        "n_imputed": int(circ_df.loc["obesity, imputed exposure alone", "n"]),
        "n_measured": int(circ_df.loc["obesity, measured exposure alone", "n"]),
    }
    # Panel c: the imputer's fingerprint. The correlation table carries NHANES
    # variable codes; the figure labels metabolites, so translate and order them
    # the same way as every other figure.
    corr = read("table_imputed_value_bmi_correlation.csv")
    corr["metabolite"] = corr.metabolite.map(
        {"URXMEP": "MEP", "URXMBP": "MBP", "URXMZP": "MBzP",
         "URXMHP": "MEHP", "URXMNP": "MiNP"})
    corr = corr.set_index("metabolite").loc[list(ORDER)].reset_index()
    fig_leakage.render(lk, circ, corr=corr, out=str(FIGURES / "fig_leakage.png"))
    made.append("fig_leakage.png")

    # Figure 6: publication growth (a dict of year -> article count) against
    # the share of the 210 audited studies reporting each safeguard.
    lit = read("table_literature_audit.csv")
    grow = read("table_literature_growth.csv")
    yrs = dict(zip(grow.year.astype(int), grow.n_articles.astype(int)))
    audit_pct = {
        "weights": yes_share(lit, "mentions_survey_weights"),
        "imputation": yes_share(lit, "mentions_imputation"),
        "leakage": yes_share(lit, "mentions_leakage_check"),
    }
    fig, _ = fig_literature_gap.render(yrs, audit_pct,
                                       panel_letter=panel_letter)
    fig.savefig(FIGURES / "fig_literature_gap.png", dpi=300,
                bbox_inches="tight")
    made.append("fig_literature_gap.png")

    print(f"[make_figures] wrote {len(made)} figures to {FIGURES}/")
    for name in made:
        print(f"  {name}")


if __name__ == "__main__":
    main()
