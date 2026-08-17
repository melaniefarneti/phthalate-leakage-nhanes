import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt

from figure_style import panel_letter

FOC = {"URXMEP": "#c0392b", "URXMBP": "#2c5f8a", "URXMZP": "#e8934a",
       "URXMHP": "#8fbfe0", "URXMNP": "#b0a08e"}
SHORT = {"URXMEP": "MEP", "URXMBP": "MBP", "URXMZP": "MBzP",
         "URXMHP": "MEHP", "URXMNP": "MiNP"}


def render(tr, ci, order, out="fig_exposure_trends.png"):
    fig, axes = plt.subplots(1, 2, figsize=(7.7, 3.2),
                             gridspec_kw={"width_ratios": [1.25, 1.0]})
    ax = axes[0]
    for c in ["URXMEP", "URXMBP", "URXMZP", "URXMHP", "URXMNP"]:
        hero = c == "URXMEP"
        ax.plot(tr.index, tr[c + "_CR"], "-o", color=FOC[c], ms=3.5,
                lw=1.8 if hero else 1.0, zorder=3 if hero else 2)
        ax.text(2018.7, tr[c + "_CR"].iloc[-1], SHORT[c], color=FOC[c], fontsize=7,
                va="center", fontweight="bold" if hero else "normal")
    ax.set_yscale("log"); ax.set_xlim(1999, 2021.5); ax.set_ylim(0.35, 400)
    ax.set_yticks([1, 3, 10, 30, 100, 300])
    ax.set_yticklabels(["1", "3", "10", "30", "100", "300"])
    ax.set_ylabel("Median (µg/g creatinine)")
    ax.set_xlabel("NHANES cycle (end year)")
    ax.set_xticks(tr.index)
    ax.set_xticklabels([str(v) for v in tr.index], rotation=45, ha="right")
    ax.set_title("Metabolite levels fell 3–4 fold over the study period", loc="left")
    ax.text(0.42, 0.93, "MEP  ρ = −0.36", transform=ax.transAxes,
            fontsize=6.5, color=FOC["URXMEP"])

    ax = axes[1]
    xs = np.arange(len(order))
    med = [ci[k][0] for k in order]
    lo = [ci[k][0] - ci[k][1] for k in order]
    hi = [ci[k][2] - ci[k][0] for k in order]
    cols = ["#8a9aa8"] * len(order); cols[2] = cols[3] = FOC["URXMEP"]
    ax.errorbar(xs, med, yerr=[lo, hi], fmt="none", ecolor="#5a6570",
                elinewidth=1.0, capsize=3, zorder=2)
    ax.scatter(xs, med, s=42, c=cols, edgecolor="white", linewidth=0.8, zorder=3)
    ax.axhline(ci["Healthy weight"][0], color="#b8c2cc", lw=0.8, ls="--", zorder=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Under-\nweight", "Healthy", "Over-\nweight",
                        "Obesity\nI", "Obesity\nII", "Obesity\nIII"], fontsize=6.5)
    ax.set_ylabel("MEP, median (µg/g creatinine)"); ax.set_ylim(38, 80)
    ax.set_title("MEP is higher in overweight and obesity I", loc="left")
    ax.text(0.97, 0.02, "Kruskal–Wallis p = 2×10⁻⁴\nbars: bootstrap 95% CI of the median",
            transform=ax.transAxes, fontsize=6.2, color="#6b7480",
            va="bottom", ha="right")

    panel_letter(axes[0], "a", dx=-0.19)
    panel_letter(axes[1], "b", dx=-0.20)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")

    r = fig.canvas.get_renderer()
    tx = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text)
          if t.get_text().strip() and t.get_visible()]
    bad = [(a.get_text()[:14], b.get_text()[:14]) for i, (a, ba) in enumerate(tx)
           for b, bb in tx[i + 1:] if ba.overlaps(bb)]
    return fig, bad