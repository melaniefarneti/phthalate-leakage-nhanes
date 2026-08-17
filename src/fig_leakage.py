import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt

from figure_style import BLUE, GREY, RED, panel_letter

RED, GREY, BLUE = "#c0392b", "#8a9aa8", "#2c5f8a"


def render(res, circ, corr=None, out="fig_leakage.png"):
    ncol = 3 if corr is not None else 2
    fig, axes = plt.subplots(1, ncol, figsize=(11.0 if ncol == 3 else 7.9, 3.5),
                             gridspec_kw={"width_ratios": [1.15, 1.0, 1.0][:ncol]})

    ax = axes[0]
    order = ["A_leak", "B_noleak", "C_demoonly", "D_phthonly", "E_permuted"]
    nice = {"A_leak": "Demographics\n+ body comp.\n+ phthalates",
            "B_noleak": "Demographics\n+ phthalates",
            "C_demoonly": "Demographics\nonly",
            "D_phthonly": "Phthalates\nonly",
            "E_permuted": "Phthalates\npermuted (null)"}
    x = np.arange(len(order))
    w = 0.36
    for k, (mdl, hatch) in enumerate({"logistic": "", "gbm": "///"}.items()):
        v = [res[(res.config == c) & (res.model == mdl)].auc.iloc[0] for c in order]
        cols = [RED if c == "A_leak" else BLUE for c in order]
        ax.bar(x + (k - 0.5) * w, v, w, color=cols, hatch=hatch, edgecolor="white",
               lw=0.6, zorder=3)
    h = [mpl.patches.Patch(facecolor=GREY, hatch=ht, edgecolor="white", label=nm)
         for nm, ht in [("Logistic", ""), ("Gradient boosting", "///")]]
    ax.legend(handles=h, fontsize=6.3, loc="upper right", frameon=False,
              handlelength=1.3, borderaxespad=0.3)
    ax.axhline(0.5, color="#4a5560", lw=0.9, ls="--", zorder=2)
    ax.text(-0.60, 0.503, "chance", fontsize=6.2, color="#6b7480", ha="left", va="bottom")
    ax.set_xlim(-0.72, 4.52)
    ax.set_xticks(x); ax.set_xticklabels([nice[c] for c in order], fontsize=5.6)
    ax.set_ylabel("Cross-validated AUC"); ax.set_ylim(0.45, 1.02)
    ax.set_title("Body-composition variables carry the signal", loc="left")
    ax.annotate("", xy=(0.05, 0.972), xytext=(1.02, 0.648),
                arrowprops=dict(arrowstyle="<->", color=RED, lw=1.1, shrinkA=1, shrinkB=1))
    ax.text(0.58, 0.845, "ΔAUC = 0.35", fontsize=6.6, color=RED, rotation=0,
            fontweight="bold", ha="left")

    ax = axes[1]
    labs = ["Imputed\nexposure", "Measured\nexposure"]
    vals = [circ["imputed_gbm"], circ["measured_gbm"]]
    bars = ax.bar([0, 1], vals, 0.5, color=[RED, BLUE], edgecolor="white", lw=0.7, zorder=3)
    for b, v, n in zip(bars, vals, [circ["n_imputed"], circ["n_measured"]]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center",
                fontsize=7.2, fontweight="bold", color=b.get_facecolor())
        ax.text(b.get_x() + b.get_width() / 2, 0.468, f"n = {n:,}", ha="center",
                fontsize=6.2, color="#6b7480")
    ax.axhline(0.5, color="#4a5560", lw=0.9, ls="--", zorder=2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(labs, fontsize=6.6)
    ax.set_ylim(0.45, 1.02); ax.set_ylabel("Cross-validated AUC")
    ax.set_title("Imputing exposure fabricates the signal", loc="left")
    ax.text(0.5, 0.92, "Phthalates alone → obesity\ngradient boosting",
            transform=ax.transAxes, fontsize=6.3, color="#6b7480", ha="center", va="top")

    if corr is not None:
        ax = axes[2]
        yy = np.arange(len(corr))
        ax.barh(yy + 0.2, corr.r_imputed.abs(), 0.36, color=RED, edgecolor="white",
                lw=0.6, label="Imputed rows", zorder=3)
        ax.barh(yy - 0.2, corr.r_measured.abs(), 0.36, color=BLUE, edgecolor="white",
                lw=0.6, label="Measured rows", zorder=3)
        ax.set_yticks(yy); ax.set_yticklabels(corr.metabolite, fontsize=6.4)
        ax.invert_yaxis()
        ax.set_xlabel("|Spearman r| with BMI")
        ax.set_xlim(0, 0.66)
        ax.set_title("The imputer wrote BMI into the exposure", loc="left")
        ax.legend(fontsize=6.3, loc="upper right", frameon=False, handlelength=1.1,
                  borderaxespad=0.3)
        panel_letter(ax, "c", dx=-0.20)

    panel_letter(axes[0], "a", dx=-0.13)
    panel_letter(axes[1], "b", dx=-0.15)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")

    r = fig.canvas.get_renderer()
    tx = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text)
          if t.get_text().strip() and t.get_visible()]
    bad = [(a.get_text()[:18], b.get_text()[:18]) for i, (a, ba) in enumerate(tx)
           for b, bb in tx[i + 1:] if ba.overlaps(bb)]
    return fig, bad