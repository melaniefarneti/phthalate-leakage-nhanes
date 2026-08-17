import numpy as np, matplotlib.pyplot as plt

from figure_style import ACC, GREEN, GREY, RED, panel_letter

ACC, GREY, RED, GREEN = "#2c6fbb", "#8a8f98", "#c0392b", "#1a7f5a"


def render(ors, contrasts, panel_letter):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3),
                             gridspec_kw={"width_ratios": [1.15, 1.0]})

    # ---- panel a: design-based odds ratios, fully adjusted ----
    ax = axes[0]
    ors = ors.iloc[::-1].reset_index(drop=True)
    ypos = np.arange(len(ors))
    for i, r in ors.iterrows():
        sig = r["hi"] < 1 or r["lo"] > 1
        col = (RED if r["OR"] < 1 else GREEN) if sig else GREY
        ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=1.7, zorder=3,
                solid_capstyle="round")
        ax.plot(r["OR"], i, "o", color=col, ms=5.2, zorder=4)
    ax.axvline(1.0, color="#3a3f47", lw=0.9, ls="--", zorder=2)
    ax.set_yticks(ypos)
    ax.set_yticklabels(ors["metabolite"], fontsize=7.4)
    ax.set_xlabel("Adjusted odds ratio of obesity\nper log-unit increase (95% CI)")
    ax.set_title("Design-based associations survive correction", fontsize=8, pad=6)
    ax.set_xlim(0.74, 1.22)
    ax.grid(axis="x", alpha=0.25, zorder=0)
    ax.grid(axis="y", visible=False)
    ax.text(0.995, 0.03, "fully adjusted, cycle-controlled\nsurvey-weighted logistic regression",
            transform=ax.transAxes, fontsize=6.0, ha="right", va="bottom", color="#5a6068")

    # ---- panel b: what the ML increment really is ----
    ax = axes[1]
    labs = ["Demographics\nonly", "Demographics\n+ phthalates", "Demographics\n+ permuted"]
    vals = [contrasts["demo"], contrasts["both"], contrasts["perm"]]
    cols = [GREY, ACC, "#cbd0d6"]
    xp = np.arange(len(labs))
    ax.bar(xp, vals, color=cols, width=0.56, zorder=3)
    for x, v in zip(xp, vals):
        ax.text(x, v + 0.006, f"{v:.3f}", ha="center", fontsize=7, color="#3a3f47")
    ax.axhline(0.5, color=RED, lw=1.0, ls=":", zorder=2)
    ax.text(2.62, 0.468, "chance", fontsize=6.2, color=RED, ha="right", va="top")
    ax.set_xticks(xp)
    ax.set_xticklabels(labs, fontsize=6.6)
    ax.set_ylabel("Cross-validated AUC")
    ax.set_ylim(0.45, 0.72)
    ax.set_title("A small but real predictive increment", fontsize=8, pad=6)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.grid(axis="x", visible=False)
    ax.text(0.5, 0.955,
            f"phthalates add ΔAUC = {contrasts['delta']:+.3f}  "
            f"[{contrasts['ci_lo']:+.3f}, {contrasts['ci_hi']:+.3f}]",
            transform=ax.transAxes, fontsize=6.4, color=ACC, ha="center", va="top")

    panel_letter(axes[0], "a", dx=-0.17)
    panel_letter(axes[1], "b", dx=-0.17)
    fig.tight_layout()

    tx = [(t, t.get_window_extent(fig.canvas.get_renderer()))
          for a in axes for t in a.texts + a.get_xticklabels() + a.get_yticklabels()
          if t.get_text() and t.get_visible()]
    bad = [(a.get_text()[:14], b.get_text()[:14]) for i, (a, ba) in enumerate(tx)
           for b, bb in tx[i + 1:] if ba.overlaps(bb)]
    return fig, bad