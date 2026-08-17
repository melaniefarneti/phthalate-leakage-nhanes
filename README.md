# Imputing the exposure fabricates the association

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.x-blue)
![R](https://img.shields.io/badge/R-4.5-blue)

> **Preprint:** Farneti MB, Ceschin DG. *Phthalate exposure and obesity in US
> adults: a small but robust association, and three leakage mechanisms that
> inflate it.* (DOI to be assigned on release — link here once posted.)

Code and result tables for the manuscript on target leakage in machine-learning
analyses of NHANES phthalate exposure and obesity (NHANES 1999–2018,
10 two-year cycles).

The paper's claim is methodological, so this repository is organised around
making the claim checkable: every number in the manuscript comes from a CSV in
`results/`, every CSV is written by one script in `src/`, and every figure is
rendered from those CSVs and nothing else.

## The result in three numbers

All three are cross-validated AUC for gradient boosting on the DXA subsample
(n = 8,402); the logistic-regression column in
`results/table_leakage_experiment.csv` tells the same story.

| quantity | value |
| --- | --- |
| AUC when body-composition variables are left in the feature set | 0.974 |
| AUC for the same outcome once they are removed | 0.638 |
| AUC of a model given exposures whose participant links were permuted | 0.638 |

The first two rows are the leakage: DXA body composition predicts an obesity
label that is defined from body size, so a model containing it reports near
perfect discrimination that has nothing to do with exposure. The third row is
the harder point — with body composition removed, permuting the exposure block
costs essentially nothing, so the exposures were carrying almost no signal in
that specification.

What survives correction is small and real. In survey-weighted logistic
regression two metabolites keep an association with obesity after creatinine
correction and full covariate adjustment, and in cross-validated prediction the
measured exposures add ΔAUC = +0.016 (95% CI +0.010 to +0.023) over demographics
alone. Two negative controls anchor that increment, and they are separate
contrasts in `results/table_final_bootstrap_contrasts.csv`: against a
demographics-only model the increment is the +0.016 above, and against a
permuted-exposure model — same features, participant links shuffled — it is
+0.022 (95% CI +0.016 to +0.029). Both bootstrap intervals exclude zero, so the
increment is not attributable to model flexibility alone.

## Reproducing

```bash
pip install -r requirements.txt

python run_all.py --figures-only   # no downloads: figures from versioned tables
python run_all.py                  # full pipeline: needs the raw NHANES files
```

`--figures-only` is the useful entry point for a reader. It re-renders all six
figures from the CSVs in `results/`, takes a few seconds, and needs no network
access and no R.

The full pipeline needs the raw NHANES `.xpt` files under `data/raw/` (set
`NHANES_RAW` to point elsewhere); `run_all.py` stops with instructions if it
cannot find them. Stage 3 needs R 4.5 with the `survey` package — if `Rscript`
is not on `PATH` that stage is skipped with a warning and the remaining stages
still run against the versioned weighted tables.

## Layout

```
run_all.py            pipeline driver, in stage order
src/
  etl_corrected.py       raw .xpt -> harmonised participant table
  build_design_table.py  derived analysis tables, incl. the DXA subsample
  weighted_models.R      survey-weighted trends, geometric means, odds ratios
  leakage_experiment.py  the five feature-set configurations
  run_leakage.py         runs them + paired bootstrap contrasts
  final_models.py        corrected nested specifications + permuted null
  make_figures.py        renders every figure from results/
  fig_*.py               one module per figure, each exposing render(...)
  figure_style.py        shared style: fonts, sizes, panel-letter placement
results/              28 CSVs — every table in the paper and supplement
figures/              the six figures at 300 dpi
```

## Notes for anyone re-running this

Three details cost time to get right and are easy to reintroduce:

1. The leakage stage runs on the DXA subsample (n = 8,402), not the main
   analytic sample, because body composition only exists there. Comparing a
   leaky configuration on one sample against a clean one on another confounds
   the leakage with the sample change.
2. The bootstrap contrasts are paired — the same resampled participants enter
   both arms. Independent resamples give intervals wide enough to hide the
   contrast this paper turns on.
3. Imputing exposure before the train/test split is the defect the paper
   documents, so `final_models.py` deliberately keeps the imputer inside the
   cross-validation pipeline. Moving it outside reproduces the inflated numbers.

## Data

NHANES is public domain and distributed by the US National Center for Health
Statistics; this repository redistributes derived summary tables only, not
participant records. Code is released under the MIT licence (`LICENSE`).
