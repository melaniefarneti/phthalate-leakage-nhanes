import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt

from figure_style import BLUE, GREY, RED, panel_letter

RED, BLUE, GREY = "#c0392b", "#2c5f8a", "#8a9aa8"


def render(gm, ors, out="fig_weighted_results.png"):
    """gm: long df [metabolite, cycle, gm, lo, hi]; ors: df [metabolite, model, OR, lo, hi, p]."""
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.4),
                             gridspec_kw={"width_ratios": [1.05, 1.0]})

    ax = axes[0]
    cols = {"MEP": RED, "MBP": BLUE, "MBzP": "#e8934a", "MEHP": "#8fbfe0", "MiNP": "#b0a08e"}
    for m, c in cols.items():
        g = gm[gm.metabolite == m]
        hero = m == "MEP"
        ax.fill_between(g.cycle, g.lo, g.hi, color=c, alpha=0.16, lw=0)
        ax.plot(g.cycle, g.gm, "-o", color=c, ms=3.2, lw=1.8 if hero else 1.0,
                zorder=3 if hero else 2)
        ax.text(2018.7, g.gm.iloc[-1], m, color=c, fontsize=7, va="center",
                fontweight="bold" if hero else "normal")
    ax.set_yscale("log"); ax.set_xlim(1999, 2021.8); ax.set_ylim(0.5, 320)
    ax.set_yticks([1, 3, 10, 30, 100, 300])
    ax.set_yticklabels(["1", "3", "10", "30", "100", "300"])
    ax.set_ylabel("Geometric mean (µg/g creatinine)")
    ax.set_xlabel("NHANES cycle (end year)")
    ax.set_xticks(sorted(gm.cycle.unique()))
    ax.set_xticklabels([str(int(v)) for v in sorted(gm.cycle.unique())],
                       rotation=45, ha="right")
    ax.set_title("Exposure fell 5–9% per year, survey-weighted", loc="left")
    ax.text(0.42, 0.94, "shaded: 95% CI\nMEP −8.8%/yr (p < 10⁻⁷⁰)",
            transform=ax.transAxes, fontsize=6.3, color="#6b7480", va="top")

    ax = axes[1]
    order = ["MEP", "MBP", "MBzP", "MEHP", "MiNP"]
    lbl = {"raw + creatinine covariate": ("Creatinine as covariate", RED, "o"),
           "creatinine-standardised ratio": ("Creatinine ratio", GREY, "s")}
    for i, m in enumerate(order):
        for j, (mod, (nm, c, mk)) in enumerate(lbl.items()):
            r = ors[(ors.metabolite == m) & (ors.model == mod)]
            if not len(r):
                continue
            y = i + (0.19 if j == 0 else -0.19)
            r = r.iloc[0]
            ax.plot([r.lo, r.hi], [y, y], color=c, lw=1.2, zorder=2,
                    solid_capstyle="butt")
            ax.plot(r.OR, y, mk, color=c, ms=4.5, mec="white", mew=0.7, zorder=3)
    ax.axvline(1.0, color="#4a5560", lw=0.9, ls="--", zorder=1)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
    ax.set_ylim(len(order) - 0.35, -0.55)   # extra band at the bottom for the legend
    ax.set_xlabel("Odds ratio for obesity, per log-unit exposure")
    ax.set_xlim(0.74, 1.22)
    ax.set_title("No consistent obesity association after adjustment", loc="left")
    h = [plt.Line2D([], [], color=c, marker=mk, ms=4.5, lw=1.2, label=nm)
         for nm, c, mk in lbl.values()]
    ax.legend(handles=h, fontsize=6.3, loc="lower center", frameon=False,
              handlelength=1.4, borderaxespad=0.1, ncol=2, columnspacing=1.2)
    ax.text(0.98, 0.97, "adjusted for age, sex,\nrace/ethnicity, income-to-poverty,\neducation, cycle",
            transform=ax.transAxes, fontsize=6.0, color="#6b7480", va="top", ha="right")

    panel_letter(axes[0], "a", dx=-0.19)
    panel_letter(axes[1], "b", dx=-0.15)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")

    r = fig.canvas.get_renderer()
    tx = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text)
          if t.get_text().strip() and t.get_visible()]
    bad = [(a.get_text()[:16], b.get_text()[:16]) for i, (a, ba) in enumerate(tx)
           for b, bb in tx[i + 1:] if ba.overlaps(bb)]
    return fig, bad