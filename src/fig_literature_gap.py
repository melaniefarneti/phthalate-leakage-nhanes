import numpy as np, matplotlib.pyplot as plt

from figure_style import ACC, GREY, RED, panel_letter

ACC, GREY, RED = "#2c6fbb", "#8a8f98", "#c0392b"


def render(yrs, audit_pct, panel_letter):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0),
                             gridspec_kw={"width_ratios": [1.25, 1.0]})

    # ---- panel a: growth of the literature ----
    ax = axes[0]
    ys = sorted(k for k in yrs if k <= 2025)
    vs = [yrs[y] for y in ys]
    ax.plot(ys, vs, "-o", color=ACC, lw=1.6, ms=3.4, zorder=3)
    ax.fill_between(ys, vs, color=ACC, alpha=0.13, zorder=2)
    ax.set_xlabel("Publication year")
    ax.set_ylabel("NHANES + machine-learning\narticles (Europe PMC)")
    ax.set_title("A literature growing 300-fold in a decade", fontsize=8, pad=6)
    ax.annotate(f"{yrs[2025]} in 2025", xy=(2025, yrs[2025]), xytext=(2019.4, 250),
                fontsize=6.6, color=ACC,
                arrowprops=dict(arrowstyle="->", color=ACC, lw=0.9))
    ax.set_xlim(2014.4, 2025.8)
    ax.set_ylim(0, max(vs) * 1.22)

    # ---- panel b: what the abstracts report ----
    ax = axes[1]
    labs = ["Complex survey\ndesign / weights", "Imputation\nprocedure", "Any leakage\ncheck"]
    vals = [audit_pct["weights"], audit_pct["imputation"], audit_pct["leakage"]]
    ypos = np.arange(len(labs))[::-1]
    ax.barh(ypos, vals, color=[GREY, GREY, RED], height=0.52, zorder=3)
    for yp, v in zip(ypos, vals):
        ax.text(v + 1.6, yp, f"{v:.1f}%", va="center", fontsize=7,
                color=RED if v == 0 else "#3a3f47")
    ax.set_yticks(ypos)
    ax.set_yticklabels(labs, fontsize=6.8)
    ax.set_xlabel("% of 210 studies reporting")
    ax.set_xlim(0, 100)
    ax.set_title("What those articles report", fontsize=8, pad=6)
    ax.grid(axis="x", alpha=0.25, zorder=0)
    ax.grid(axis="y", visible=False)

    panel_letter(axes[0], "a", dx=-0.16)
    panel_letter(axes[1], "b", dx=-0.30)
    fig.tight_layout()

    tx = [(t, t.get_window_extent(fig.canvas.get_renderer()))
          for a in axes for t in a.texts + a.get_xticklabels() + a.get_yticklabels()
          if t.get_text() and t.get_visible()]
    bad = [(a.get_text()[:12], b.get_text()[:12]) for i, (a, ba) in enumerate(tx)
           for b, bb in tx[i + 1:] if ba.overlaps(bb)]
    return fig, bad