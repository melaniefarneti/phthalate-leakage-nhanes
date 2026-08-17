"""Corrected NHANES ETL: builds the analytic table from raw .xpt files.

Fixes the defect in the thesis pipeline (`zip(dfs, year)` truncated 98 source
files to 10 and assigned cycle labels by list position). Here the cycle is
carried explicitly with every file and asserted, and the urinary-exposure block
is NEVER imputed -- rows without a real measurement are dropped from the
exposure sample rather than filled.

Join key: SEQN. Verified globally unique across continuous NHANES cycles.
"""
import os, re
import numpy as np
import pandas as pd

RAW = os.environ.get("NHANES_RAW", "data/raw")   # override with NHANES_RAW=/path
PH7 = ["URXMBP", "URXMCP", "URXMEP", "URXMHP", "URXMNP", "URXMOP", "URXMZP"]
PH5 = ["URXMBP", "URXMEP", "URXMHP", "URXMNP", "URXMZP"]   # measured in all 10 cycles

PH_NAMES = {
    "URXMBP": "Mono-n-butyl phthalate (ng/mL)",
    "URXMCP": "Mono-cyclohexyl phthalate (ng/mL)",
    "URXMEP": "Mono-ethyl phthalate (ng/mL)",
    "URXMHP": "Mono-2-ethylhexyl phthalate (ng/mL)",
    "URXMNP": "Mono-isononyl phthalate (ng/mL)",
    "URXMOP": "Mono-n-octyl phthalate (ng/mL)",
    "URXMZP": "Mono-benzyl phthalate (ng/mL)",
}
# DXA / circumference variables that are near-redeterminations of the target
LEAKAGE = ["BMXWAIST", "DXXTRFAT", "DXDSTFAT", "DXDTOFAT", "DXDTOPF", "DXDSTPF", "DXDTRPF", "DXXTRLI"]

CYCLES = {  # directory year -> cycle end year (the label the thesis meant)
    "1999-2000": 2000, "2001-2002": 2002, "2003-2004": 2004, "2005-2006": 2006,
    "2007-2008": 2008, "2009-2010": 2010, "2011-2012": 2012, "2013-2014": 2014,
    "2015-2016": 2016, "2017-2018": 2018,
}


def _find(cycle_dir, *stems):
    """Locate a downloaded .xpt for `cycle_dir` matching any stem. Cycle comes
    from the filename prefix -- never from position in a list."""
    for f in sorted(os.listdir(RAW)):
        if not f.startswith(cycle_dir):
            continue
        stem = f[len(cycle_dir) + 1:].replace(".xpt", "").upper()
        for s in stems:
            if stem == s.upper() or re.fullmatch(s.upper() + r"(_[A-J])?", stem):
                return os.path.join(RAW, f)
    return None


def _read(path, keep):
    d = pd.read_sas(path, format="xport")
    cols = ["SEQN"] + [c for c in keep if c in d.columns and c != "SEQN"]
    return d[cols].copy()


def load_cycle(cycle_dir):
    """Return one wide row per participant for a single cycle, cycle label attached."""
    year = CYCLES[cycle_dir]

    demo = _read(_find(cycle_dir, "DEMO"),
                 ["RIAGENDR", "RIDAGEYR", "RIDRETH1", "DMDEDUC2", "DMDMARTL",
                  "INDFMPIR", "RIDEXPRG", "WTMEC2YR", "SDMVSTRA", "SDMVPSU"])
    bmx = _read(_find(cycle_dir, "BMX"), ["BMXBMI", "BMXWT", "BMXHT", "BMXWAIST"])

    ph_path = _find(cycle_dir, "PHPYPA", "PHTHTE", "L24PH")
    ph_keep = PH7 + ["URXUCR", "WTSPH2YR", "WTSB2YR", "WTSA2YR"]
    ph_keep += [c for c in pd.read_sas(ph_path, format="xport").columns
                if c.startswith("URD") and c.endswith("LC")]
    ph = _read(ph_path, ph_keep)
    # harmonise the subsample weight, whose variable name changes across cycles
    wcol = next((c for c in ["WTSPH2YR", "WTSB2YR", "WTSA2YR"] if c in ph.columns), None)
    ph["WT_SUBSAMPLE"] = ph[wcol] if wcol else np.nan
    ph = ph.drop(columns=[c for c in ["WTSPH2YR", "WTSB2YR", "WTSA2YR"] if c in ph.columns])

    # creatinine moved out of the phthalate file in 2015-2016 and later
    if "URXUCR" not in ph.columns:
        alb = _find(cycle_dir, "ALB_CR")
        if alb is not None:
            ph = ph.merge(_read(alb, ["URXUCR"]), on="SEQN", how="left")

    dxa = None
    dxa_path = _find(cycle_dir, "DXX", "DXXAG", "DXXFEM")
    if dxa_path is not None:
        dxa = _read(dxa_path, ["_MULT_", "DXDTOFAT", "DXXTRFAT", "DXDSTFAT",
                               "DXDTOPF", "DXDSTPF", "DXDTRPF", "DXXTRLI"])
        # NHANES released DXA for 1999-2006 as FIVE multiply-imputed replicates per
        # participant (`_MULT_` = 1..5). Averaging the replicates understates
        # between-imputation variance -- acceptable here only because DXA enters as a
        # leakage-sensitivity covariate, never as an outcome. Documented in Methods.
        if "_MULT_" in dxa.columns and dxa.SEQN.duplicated().any():
            n_rep = int(dxa.groupby("SEQN")["_MULT_"].size().max())
            dxa = dxa.drop(columns=["_MULT_"]).groupby("SEQN", as_index=False).mean()
            dxa.attrs["mi_replicates_averaged"] = n_rep
        else:
            dxa = dxa.drop(columns=[c for c in ["_MULT_"] if c in dxa.columns])
        assert dxa.SEQN.is_unique, f"DXA not one row per person in {cycle_dir}"

    diet_path = _find(cycle_dir, "DRXTOT", "DR1TOT")
    diet = None
    if diet_path is not None:
        dcols = pd.read_sas(diet_path, format="xport").columns
        pick = {}
        for canon, alts in [("KCAL", ["DR1TKCAL", "DRXTKCAL"]),
                            ("SUGR", ["DR1TSUGR", "DRXTSUGR"]),
                            ("TFAT", ["DR1TTFAT", "DRXTTFAT"]),
                            ("FIBE", ["DR1TFIBE", "DRXTFIBE"])]:
            hit = next((a for a in alts if a in dcols), None)
            if hit:
                pick[hit] = "DIET_" + canon
        if pick:
            diet = _read(diet_path, list(pick)).rename(columns=pick)

    out = demo.merge(bmx, on="SEQN", how="left").merge(ph, on="SEQN", how="left")
    for extra in (dxa, diet):
        if extra is not None:
            out = out.merge(extra, on="SEQN", how="left")
    out.insert(1, "cycle", year)          # from the filename, not from a zip position
    return out


def build(cycle_dirs=None):
    cycle_dirs = cycle_dirs or list(CYCLES)
    frames = [load_cycle(c) for c in cycle_dirs]
    assert len(frames) == len(cycle_dirs), "one frame per cycle -- the truncation bug"
    df = pd.concat(frames, ignore_index=True, sort=False)
    assert df.SEQN.is_unique, "SEQN must be globally unique across cycles"
    assert sorted(df.cycle.unique()) == sorted(CYCLES[c] for c in cycle_dirs)
    return df


# ---- derived variables -------------------------------------------------------

WHO_CUTS = [(18.5, "Underweight"), (25, "Healthy weight"), (30, "Overweight"),
            (35, "Obesity class I"), (40, "Obesity class II"), (np.inf, "Obesity class III")]
WHO_ORDER = [c[1] for c in WHO_CUTS]


def add_derived(df):
    df = df.copy()
    df["bmi_class"] = pd.cut(df.BMXBMI, [0] + [c[0] for c in WHO_CUTS],
                             labels=WHO_ORDER, right=False)
    df["bmi_class"] = df.bmi_class.cat.set_categories(WHO_ORDER, ordered=True)

    # creatinine-standardised metabolites (ug per g creatinine), the exposure-science
    # convention for urine dilution; kept alongside the raw ng/mL values
    for c in PH7:
        if c in df.columns:
            df[c + "_CR"] = np.where(df.URXUCR > 0, df[c] / df.URXUCR * 100, np.nan)

    # missingness indicators -- absence as information, not filled away
    for c in PH7 + ["INDFMPIR", "DMDEDUC2", "BMXWAIST"] + LEAKAGE:
        if c in df.columns:
            df["miss_" + c] = df[c].isna().astype("int8")
    return df


def analytic_sample(df, metabolites=PH5, min_age=20, require_dxa=False):
    """Adults with a real exposure measurement and a measured BMI. No imputation
    of the exposure block: a row without a laboratory value is not in the sample."""
    m = [c for c in metabolites if c in df.columns]
    keep = df[m].notna().any(axis=1) & df.BMXBMI.notna() & (df.RIDAGEYR >= min_age)
    keep &= df.RIDEXPRG.ne(1) | df.RIDEXPRG.isna()      # exclude known pregnancy
    if require_dxa:
        dxa_cols = [c for c in LEAKAGE if c.startswith("DXD") or c.startswith("DXX")]
        keep &= df[dxa_cols].notna().any(axis=1)
    return df.loc[keep].copy()
