import os
import matplotlib as mpl
from matplotlib import font_manager

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

src = Path(__file__).resolve().parents[1] / "work/supplement"
for name in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
    font_manager.fontManager.addfont(str(Path(os.environ["BHP_FONT_DIR"]) / name))
tab = pd.read_csv(src / "calibration.csv")
mpl.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.7,
        "xtick.direction": "in",
        "ytick.direction": "in",
    }
)
fig, axes = plt.subplots(2, 3, figsize=(6.25, 4.75), sharex=True, sharey=True)
fig.subplots_adjust(left=0.1, right=0.98, bottom=0.155, top=0.93, wspace=0.16, hspace=0.32)
for i, split in enumerate(["validation", "test"]):
    for j, (r, scope, label) in enumerate(
        [("SPE9", "all", "SPE9"), ("Norne", "all", "Norne"), ("Norne", "B-2H", "Norne, B-2H")]
    ):
        ax = axes[i, j]
        ax.set_title(f"({chr(97 + i * 3 + j)}) {label} · {split}", fontsize=9.5)
        ax.plot([0, 1], [0, 1], color=".6", lw=0.7, ls=":")
        ax.set(
            xticks=[0, 0.25, 0.5, 0.75, 1],
            yticks=[0, 0.25, 0.5, 0.75, 1],
            xlim=(-0.03, 1.03),
            ylim=(-0.03, 1.03),
        )
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.tick_params(length=2.7, pad=2)
        ax.set_aspect("equal")
        if not j:
            ax.set_ylabel("Observed fraction")
        for seed, color, shape, style, title in [
            (0, "#222222", "s", "--", "Well and day"),
            (17, "#922e37", "o", "-", "E, seed 17"),
            (29, "#18528f", "^", "-", "E, seed 29"),
            (43, "#237165", "D", "-", "E, seed 43"),
        ]:
            t = tab[
                (tab.reservoir == r)
                & (tab.scope == scope)
                & (tab.split == split)
                & (tab.seed == seed)
            ].sort_values("bin")
            assert len(t) == 10
            ax.plot(
                t.mean_probability,
                t.observed,
                color=color,
                marker=shape,
                ms=3.1,
                lw=0.85,
                ls=style,
                markerfacecolor="white",
                markeredgewidth=0.8,
                label=title,
            )
fig.supxlabel("Mean predicted probability of BHP control", fontsize=10, y=0.077)
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="lower center",
    frameon=False,
    ncol=4,
    fontsize=9,
    handlelength=2.3,
)
fig.savefig(src / "calibration.png", dpi=600)
fig.savefig(src / "calibration.pdf")
plt.close(fig)
