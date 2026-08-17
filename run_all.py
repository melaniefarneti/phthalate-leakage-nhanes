"""Reproduce every table and figure in the paper, in order.

    python run_all.py                # full pipeline, needs raw .xpt files
    python run_all.py --figures-only # re-render figures from the shipped tables

Stage 1 (the ETL) is the only stage that needs the raw NHANES files. Set
NHANES_RAW to point at them; see data/README.md for the download list. The
results/ tables are committed, so --figures-only reproduces every figure in the
paper without downloading anything.

Stage 3 needs R with the survey package. If Rscript is not on PATH the stage is
skipped with a warning rather than failing the run, and the committed weighted
tables are used for the figures.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def run_python(script, label):
    print(f"\n=== {label} ({script}) ".ljust(78, "=") + "\n", flush=True)
    r = subprocess.run([sys.executable, str(SRC / script)], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"[run_all] {script} failed with exit code {r.returncode}")


def run_r(script, label):
    print(f"\n=== {label} ({script}) ".ljust(78, "=") + "\n", flush=True)
    if shutil.which("Rscript") is None:
        print("[run_all] WARNING: Rscript not found -- skipping the design-based stage.\n"
              "          The committed results/table_weighted_*.csv are used instead.\n"
              "          Install R and the survey package to recompute them.")
        return
    r = subprocess.run(["Rscript", str(SRC / script)], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"[run_all] {script} failed with exit code {r.returncode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures-only", action="store_true",
                    help="skip stages 1-4 and re-render figures from results/")
    args = ap.parse_args()

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)

    if not args.figures_only:
        raw = Path(os.environ.get("NHANES_RAW", ROOT / "data/raw"))
        if not raw.is_dir() or not any(raw.rglob("*.XPT")) and not any(raw.rglob("*.xpt")):
            sys.exit(f"[run_all] no raw NHANES .xpt files under {raw}.\n"
                     f"          See data/README.md, or use --figures-only.")
        run_python("build_design_table.py", "Stage 1/2  ETL and derived tables")
        run_r("weighted_models.R", "Stage 3    Design-based weighted analysis")
        run_python("run_leakage.py", "Stage 4a   Leakage quantification")
        run_python("final_models.py", "Stage 4b   Corrected predictive models")

    run_python("make_figures.py", "Stage 5    Figures")
    print("\n[run_all] done. Tables in results/, figures in figures/.")


if __name__ == "__main__":
    main()
