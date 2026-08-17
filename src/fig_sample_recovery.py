"""Figure 1: recovery of the real measured subsample.

Reads the two coverage tables produced by the ETL stage and plots the
per-cycle measured subsample against the sizes the audited pipeline
claimed. Run from the repository root after run_all.py.
"""
import pandas as pd
import matplotlib.pyplot as plt

from figure_style import apply_figure_style, panel_letter

an = pd.read_csv("results/table_analytic_sample_sizes.csv")
cov = pd.read_csv("results/table_true_phthalate_coverage.csv")

apply_figure_style()
staged_claim, staged_no_source = 17606, 9262

bars = [("Staged table\n(claimed)", staged_claim, "#d8d8d8", "#a0a0a0"),
        ("...of which no\nsource file existed", staged_no_source, "#c0392b", "#7b1f14"),
        ("Real: 5 metabolites\n10 cycles", int(an["PH+BMI"].sum()), "#2c5f8a", "#1d4260"),
        ("Real: 7 metabolites\n2000-2010", int(an[an.n_PH7==7]["PH+BMI"].sum()), "#8fbfe0", "#5a8fb5")]

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw={"width_ratios":[1.15,1.0]})
ax = axes[0]
x = an.cycle.values
ax.plot(x, an.phthalate, "-o", color="#c0392b", ms=4.5, lw=1.4, zorder=3, label="phthalates measured")
ax.plot(x, an["PH+BMI"], "-s", color="#2c5f8a", ms=4, lw=1.2, zorder=2, label="+ measured BMI")
ax.plot(x, an["PH+BMI+DXA"], "-^", color="#8fbfe0", ms=4, lw=1.0, zorder=1, label="+ DXA body composition")
for cy in [2008, 2010, 2018]:
    ax.text(cy, 130, "n.d.", ha="center", va="bottom", fontsize=6, color="#5a8fb5")
ax.set_xticks(x); ax.set_xticklabels([str(v) for v in x], rotation=45, ha="right")
ax.set_ylim(0, 3450); ax.set_ylabel("Participants with real measurements")
ax.set_xlabel("NHANES cycle (end year)")
ax.set_title("Measured subsample is stable across cycles", loc="left")
ax.legend(frameon=False, loc="lower right", fontsize=6.5, bbox_to_anchor=(1.01, 0.02))

ax = axes[1]
for i,(lab,v,fc,ec) in enumerate(bars):
    ax.barh(i, v, color=fc, edgecolor=ec, lw=0.7, height=0.6)
    ax.text(v+500, i, f"{v/1000:.1f}k", va="center", fontsize=7.5,
            fontweight="bold" if i>=2 else "normal", color="#202020")
ax.set_yticks(range(4)); ax.set_yticklabels([b[0] for b in bars], fontsize=6.8)
ax.invert_yaxis(); ax.set_xlim(0, 33000)
ax.set_xlabel("Participants with real measurements")
ax.set_xticks([0,10000,20000,30000]); ax.set_xticklabels(["0","10k","20k","30k"])
ax.set_title("Real data exceed the imputed table", loc="left")
panel_letter(axes[0],"a", dx=-0.22); panel_letter(axes[1],"b", dx=-0.44)
fig.tight_layout(); fig.savefig("figures/fig_sample_recovery.png", dpi=300, bbox_inches="tight")