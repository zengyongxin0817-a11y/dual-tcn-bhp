"""Result figures 5–15. Unmodified archived arrays, fixed case and seed selection."""

from pathlib import Path
import sys, os
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle, Ellipse, ConnectionPatch
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.ticker import AutoMinorLocator
import matplotlib.patheffects as pe
import fitz

ROOT = Path(__file__).resolve().parents[1] / "work/figures"
ROOTDATA = ROOT


def folder(n):
    return ROOTDATA / f"chapter03_{n}"


def arr(n):
    return np.load(folder(n) / "inputs.npz", allow_pickle=False)


def csv(n, name):
    return pd.read_csv(folder(n) / (name + ".csv"), float_precision="round_trip")


for name in ["times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"]:
    fm.fontManager.addfont(str(Path(os.environ["BHP_FONT_DIR"]) / name))
mpl.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 8.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "path.simplify": False,
        "axes.linewidth": 0.78,
        "axes.edgecolor": "black",
        "axes.grid": False,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": "black",
        "axes.labelcolor": "black",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.color": "black",
        "ytick.color": "black",
        "legend.frameon": False,
        "lines.solid_capstyle": "round",
        "legend.handlelength": 2.5,
        "legend.handletextpad": 0.55,
        "legend.columnspacing": 1.35,
        "legend.labelspacing": 0.22,
        "legend.borderaxespad": 0.3,
        "axes.unicode_minus": True,
    }
)
BLUE, RED, PALE, INK = "#174FA5", "#A01B28", "#EFC4C6", "black"
DASH = (0, (4.4, 2.5))
R = ["SPE9", "Norne"]
width_mm = 180


def page(h):
    fig = plt.figure(figsize=(width_mm / 25.4, h / 25.4))

    def axis(x, y, w, v, minor=True):
        a = fig.add_axes([x / width_mm, 1 - (y + v) / h, w / width_mm, v / h])
        a.tick_params(
            which="major",
            direction="in",
            length=3,
            width=0.68,
            labelsize=8.3,
            top=True,
            right=True,
            pad=2.5,
        )
        a.tick_params(which="minor", direction="in", length=1.6, width=0.5, top=True, right=True)
        if minor:
            a.xaxis.set_minor_locator(AutoMinorLocator(2))
            a.yaxis.set_minor_locator(AutoMinorLocator(2))
        a.grid(False)
        return a

    def tx(x, y, s, sz=8, ha="left", bold=False, **kw):
        return fig.text(
            x / width_mm,
            1 - y / h,
            s,
            ha=ha,
            va="center",
            fontsize=sz,
            fontweight="bold" if bold else "normal",
            **kw,
        )

    def head(x, y, k, s):
        tx(x, y, "(" + k + ")   " + s, 9.3, bold=True)

    return fig, axis, tx, head


def mark(c, s, m="o", open=False, ls="", size=4.4):
    return Line2D(
        [],
        [],
        marker=m,
        ls=ls,
        color=c,
        lw=1.1,
        mew=0.9,
        ms=size,
        mfc="white" if open else c,
        label=s,
    )


def line(c, s, ls="-", lw=1.1):
    return Line2D([], [], ls=ls, color=c, lw=lw, label=s)


def curve_key():
    return [
        line(INK, "Fine grid", lw=1.27),
        line(BLUE, "Coarse grid", DASH),
        line(RED, "Dual TCN (seed 17)"),
        Patch(fc=PALE, ec="none", label="Seed range (17, 29, 43)"),
    ]


def legend(a, hs, loc="upper right", size=7.6, **kw):
    return a.legend(handles=hs, loc=loc, fontsize=size, **kw)


def curve(a, x, values, reference=True, scale=1):
    if reference:
        a.plot(x, values[0], color=INK, lw=1.27 * scale, zorder=4)
        values = values[1:]
    else:
        a.axhline(0, color=INK, lw=0.55, zorder=1)
    a.fill_between(x, values[1:].min(0), values[1:].max(0), color=PALE, alpha=0.8, lw=0, zorder=2)
    a.plot(x, values[1], color=RED, lw=1.02 * scale, zorder=5)
    a.plot(x, values[0], color=BLUE, ls=DASH, lw=0.96 * scale, zorder=6)


def arrow(a, text, pt, at, **kw):
    return a.annotate(
        text,
        pt,
        xytext=at,
        fontsize=7.5,
        arrowprops=dict(arrowstyle="->", color=INK, shrinkA=1.5, shrinkB=2, lw=0.68),
        **kw,
    )


def save(fig, n):
    path = ROOT / f"Fig{n:02d}"
    fig.savefig(path.with_suffix(".pdf"), metadata={"Title": f"Figure {n}"})
    fig.savefig(path.with_suffix(".png"), dpi=600)
    plt.close(fig)
    with fitz.open(path.with_suffix(".pdf")) as pdf:
        p = pdf[0]
        assert not p.get_images() and len(p.get_drawings()) > 0
        assert all("TimesNewRoman" in f[3] for f in p.get_fonts()), p.get_fonts()
        outside = [w[:5] for w in p.get_text("words") if not p.rect.contains(fitz.Rect(w[:4]))]
        print(n, "out of bounds", outside, "paths", len(p.get_drawings()), flush=True)
        p.get_pixmap(matrix=fitz.Matrix(1.62, 1.62)).save(ROOT / f"proof{n}.png")


def fig5():
    d = arr(1)
    fig, axis, tx, head = page(146)
    cmap = LinearSegmentedColormap.from_list("target", ["#F7F9FE", "#B0C9EA", "#4A79B3", "#14376A"])
    norm = Normalize(100, 1500)
    for i, case in enumerate(["Y01", "Y02"]):
        x = 14 + 86 * i
        head(x, 4, "ab"[i], "SPE9   " + case)
        a = axis(x, 8, 76, 62, False)
        vals = d[case]
        assert vals.shape == (25, 900) and vals.min() >= 100 and vals.max() <= 1500
        for j, row in enumerate(vals):
            edges = np.r_[0, np.where(np.diff(row) != 0)[0] + 1, 900]
            for lo, hi in zip(edges[:-1], edges[1:]):
                a.add_patch(
                    Rectangle(
                        (lo, j + 1.5),
                        hi - lo,
                        1,
                        facecolor=cmap(norm(row[lo])),
                        edgecolor="#ffffff",
                        lw=0.29,
                    )
                )
        a.set(
            xlim=(0, 900),
            ylim=(26.5, 1.5),
            xticks=np.arange(0, 901, 150),
            yticks=np.arange(2, 27, 2),
            xlabel="Time (d)",
            ylabel="Producer number",
        )
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=axis(61, 83, 99, 3.2, False),
        orientation="horizontal",
        ticks=np.arange(100, 1501, 200),
    )
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.ax.tick_params(top=False, labelsize=8)
    tx(56, 84.6, "Target oil rate (STB/d)", 8.5, "right")
    head(14, 98, "c", "Norne   Target oil rate (Sm³/d)")
    fig.legend(
        handles=[line(BLUE, "T01", DASH), line(RED, "T02")],
        loc="center",
        bbox_to_anchor=(0.82, 1 - 98 / 146),
        ncol=2,
        fontsize=8.4,
    )
    for i, (name, lim, ticks) in enumerate(
        [
            ("B-2H", (3370, 4040), [3400, 3600, 3800, 4000]),
            ("B-3H", (1140, 1320), [1150, 1200, 1250, 1300]),
            ("D-2H", (3570, 3845), [3600, 3700, 3800]),
            ("E-2H", (1650, 1930), [1700, 1800, 1900]),
        ]
    ):
        a = axis(13 + i * 44.4, 107, 31, 29)
        a.set_title(name, fontsize=8.8, pad=3)
        a.set(xlim=(0, 180), ylim=lim, xticks=[0, 60, 120, 180], yticks=ticks, xlabel="Time (d)")
        for case, col, ls in [("T01", BLUE, DASH), ("T02", RED, "-")]:
            v = d[case][i]
            assert (
                np.all(v.reshape(3, 60) == v[::60, None]) and lim[0] < v.min() <= v.max() < lim[1]
            )
            a.stairs(v[::60], [0, 60, 120, 180], baseline=None, lw=1.2, ls=ls, color=col)
    save(fig, 5)


def fig6():
    d = arr(2)
    fig, axis, tx, head = page(163)
    for i, k in enumerate(["SPE9typ", "SPE9min", "Nornetyp", "Nornemin"]):
        p = d[k + "p"]
        m = d[k + "m"]
        day = np.arange(1, p.shape[1] + 1)
        valid = m[0] == 1
        e = p[1:] - p[0]
        mae = abs(e[:, valid]).mean(1)
        np.testing.assert_allclose(mae, d[k + "v"], atol=1e-9, rtol=0)
        assert valid.sum() == [900, 90, 180, 180][i]
        x, y = 15 + 89 * (i % 2), 8 + 81 * (i // 2)
        head(x, y - 4, "abcd"[i], R[i // 2] + "    " + str(d[k + "name"]))
        a = axis(x, y, 72, 38)
        b = axis(x, y + 42.5, 72, 21.5)
        curve(a, day, p)
        curve(b, day[valid], e[:, valid], False)
        a.set(
            xlim=(0, day[-1]),
            ylim=[(800, 4020), (850, 3170), (116, 178), (147, 228)][i],
            xticks=np.arange(0, day[-1] + 1, 180 if i < 2 else 30),
            yticks=[
                [1000, 1500, 2000, 2500, 3000, 3500],
                [1000, 1500, 2000, 2500, 3000],
                [120, 130, 140, 150, 160, 170],
                [150, 165, 180, 195, 210, 225],
            ][i],
            ylabel="BHP (psia)" if i < 2 else "BHP (bara)",
        )
        b.set(
            xlim=(0, valid.sum()),
            ylim=[(-650, 245), (-710, 570), (-0.45, 2.88), (-11, 9)][i],
            xticks=np.arange(0, valid.sum() + 1, 180 if i == 0 else 30),
            yticks=[[-600, -400, -200, 0, 200], [-600, -300, 0, 300], [0, 1, 2], [-10, -5, 0, 5]][
                i
            ],
            ylabel="Error (psi)" if i < 2 else "Error (bar)",
            xlabel="Time under fine-grid ORAT (d)" if i == 1 else "Time (d)",
        )
        prec = 1 if i < 2 else 3
        a.text(
            0.975,
            0.91,
            f"ORAT MAE  {mae[0]:.{prec}f} → {mae[1:].mean():.{prec}f} "
            + ("psi" if i < 2 else "bar"),
            transform=a.transAxes,
            ha="right",
            va="center",
            fontsize=7.55,
        )
        if i == 0:
            legend(
                b,
                curve_key(),
                loc="lower left",
                size=7.1,
                ncol=2,
                handlelength=2.0,
                columnspacing=1.05,
            )
            a.add_patch(
                Ellipse(
                    (811, 1580), 145, 1110, fill=False, lw=0.68, ls=(0, (3, 2)), ec=INK, zorder=7
                )
            )
        if i == 1:
            first = day[m[0] == 2][0]
            assert (
                first == 91
                and m[0, 89] == 1
                and p[0, 89] > 1000
                and np.isclose(p[0, 90], 1000, atol=1e-7, rtol=0)
            )
            assert day[np.isclose(p[2], 1000, rtol=0, atol=1e-7)][0] == 62
            a.axvline(first, ls=(0, (2, 2)), lw=0.7, color=INK, zorder=1)
            zoom = a.inset_axes([0.375, 0.255, 0.53, 0.485])
            curve(zoom, day, p, scale=0.84)
            zoom.set(
                xlim=(40, 120),
                ylim=(935, 1920),
                xticks=[40, 60, 80, 100, 120],
                yticks=[1000, 1400, 1800],
            )
            zoom.tick_params(
                which="major",
                top=True,
                right=True,
                direction="in",
                labelsize=7.1,
                pad=1.5,
                labelleft=False,
                labelright=True,
            )
            zoom.axvline(first, color=INK, ls=(0, (2, 2)), lw=0.65, zorder=1)
            for t, col in [(62, RED), (first, INK)]:
                zoom.plot(t, 1000, marker="o", mfc="white", mec=col, ms=3.4, mew=0.9, zorder=8)
            zoom.text(94, 1710, "Day 91", fontsize=7.3)
            arrow(zoom, "Day 62", (62, 1000), (43, 1120))
            a.add_patch(Rectangle((40, 935), 80, 985, fill=False, ec=INK, lw=0.66, zorder=7))
            for h, edge in [(1920, 1), (935, 0)]:
                conn = ConnectionPatch(
                    (120, h),
                    (0, edge),
                    "data",
                    "axes fraction",
                    axesA=a,
                    axesB=zoom,
                    color="#555555",
                    lw=0.57,
                    zorder=2,
                )
                a.add_artist(conn)
        if i == 2:
            b.add_patch(Ellipse((111, 2.08), 56, 1.15, fill=False, lw=0.68, ls=(0, (3, 2)), ec=INK))
        if i == 3:
            lr = day[m[1] == 3]
            assert lr.size == 152 and np.all(p[2:, lr - 1] == p[1, lr - 1])
            for g in np.split(lr, np.where(np.diff(lr) > 1)[0] + 1):
                a.plot([g[0], g[0], g[-1], g[-1]], [210, 211, 211, 210], lw=0.65, color=INK)
            a.text(65, 212.1, "Coarse LRAT", fontsize=7.3, ha="center", va="bottom")
    save(fig, 6)


def fig7():
    d = arr(2)
    fig, axis, tx, head = page(165)
    for i, r in enumerate(R):
        edges = d[r + "edges"]
        mid = (edges[:-1] + edges[1:]) / 2
        ticks = [1000, 1600, 2200, 2800, 3400] if not i else [60, 100, 140, 180, 220]
        unit = ["psia", "bara"][i]
        norm = LogNorm(0.001 if i else 0.00002, 2 if i else 0.25)
        for j, tag in enumerate(["raw", "fixed"]):
            x = 15 + 88 * j
            y = 8 + 82 * i
            head(x, y - 4, "abcd"[i * 2 + j], r + "    " + ["Coarse grid", "Dual TCN"][j])
            a = axis(x, y, 63, 63)
            ct = d[r + tag]
            ix, iy = np.nonzero(ct)
            n = int(d[r + "n"]) * (1 + 2 * j)
            assert ct.shape == (180, 180) and ct.sum() == n
            frac = 100 * ct[ix, iy] / n
            assert norm.vmin <= frac.min() <= frac.max() <= norm.vmax
            order = np.argsort(frac)
            cmap = LinearSegmentedColormap.from_list(
                "frequency",
                ["#C5D6EC", "#82A3CD", "#174FA5", "#0D244B"]
                if not j
                else ["#F3CBCB", "#DC898B", "#A01B28", "#540D1A"],
            )
            a.scatter(
                mid[ix[order]],
                mid[iy[order]],
                c=frac[order],
                s=1.18,
                marker="s",
                lw=0,
                cmap=cmap,
                norm=norm,
            )
            a.plot(
                edges[[0, -1]],
                edges[[0, -1]],
                color=INK,
                ls=DASH,
                lw=0.76,
                path_effects=[pe.Stroke(linewidth=1.35, foreground="white"), pe.Normal()],
            )
            a.set(
                xlim=edges[[0, -1]],
                ylim=edges[[0, -1]],
                xticks=ticks,
                yticks=ticks,
                xlabel="Fine-grid BHP (" + unit + ")",
                ylabel="Predicted BHP (" + unit + ")",
            )
            a.text(0.04, 0.958, f"{n:,} pairs", transform=a.transAxes, va="top", fontsize=8)
            bar = fig.colorbar(
                mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=axis(x + 65, y + 12, 3, 44, False)
            )
            bar.solids.set_rasterized(False)
            bar.solids.set_edgecolor("face")
            vals = [0.001, 0.01, 0.1, 1] if i else [0.0001, 0.001, 0.01, 0.1]
            bar.set_ticks(vals, labels=[f"{v:g}" for v in vals])
            bar.ax.minorticks_off()
            bar.ax.tick_params(labelsize=7.5, pad=1.6)
            tx(x + 69, y + 7, "Pairs (%)", 7.8, "center")
    save(fig, 7)


def fig8():
    d = arr(2)
    fig, axis, tx, head = page(131)
    for i, r in enumerate(R):
        w = d[r + "well"]
        raw = w[:, :, 0].mean(0)
        seeds = w[:, :, 1:].mean(0)
        corr = seeds.mean(1)
        bad = (w[:, :, 0] < w[:, :, 1:].mean(2)).sum(0)
        if not i:
            head(15, 4, "a", "SPE9   64 test schedules")
            a = axis(15, 9, 161, 56, False)
            x = np.arange(2, 27)
            a.set(
                xticks=x,
                xlim=(1.4, 26.6),
                ylim=(0, 555),
                yticks=np.arange(0, 501, 100),
                ylabel="ORAT MAE (psi)",
                xlabel="Producer number",
            )
            a.vlines(x, corr, raw, color="#858585", lw=0.85, zorder=1)
            a.plot(x, raw, marker="s", ms=4.6, mew=1.05, mfc="white", mec=BLUE, ls="", zorder=3)
            a.errorbar(
                x,
                corr,
                yerr=[corr - seeds.min(1), seeds.max(1) - corr],
                color=RED,
                fmt="o",
                ms=4.1,
                lw=0.85,
                capsize=2,
                capthick=0.85,
                zorder=4,
            )
            for j, num in enumerate(bad):
                a.text(
                    x[j],
                    -0.33,
                    str(num),
                    transform=a.get_xaxis_transform(),
                    ha="center",
                    fontsize=8.4,
                    weight="bold" if num else "normal",
                    color=RED if num else INK,
                )
            tx(11, 82.5, "Worse", 8, "right", True)
            legend(
                a,
                [
                    mark(BLUE, "Coarse grid", "s", True),
                    a.errorbar(
                        [],
                        [],
                        yerr=1,
                        fmt="o",
                        ms=4.1,
                        lw=0.85,
                        color=RED,
                        capsize=2,
                        label="Dual TCN (mean and seed range)",
                    ),
                ],
                loc="upper left",
                size=7.65,
                bbox_to_anchor=(0.015, 0.995),
            )
        else:
            head(15, 89, "b", "Norne   32 test schedules")
            a = axis(15, 95, 118, 26, False)
            y = np.arange(4)
            a.set(
                yticks=y,
                yticklabels=d[r + "w"],
                xticks=np.arange(0, 15, 2),
                xlim=(-0.25, 14.5),
                ylim=(3.5, -0.5),
                xlabel="ORAT MAE (bar)",
            )
            a.hlines(y, corr, raw, color="#858585", lw=0.85)
            a.plot(raw, y, marker="s", ms=4.6, mew=1.05, mfc="white", mec=BLUE, ls="")
            a.errorbar(
                corr,
                y,
                xerr=[corr - seeds.min(1), seeds.max(1) - corr],
                fmt="o",
                ms=4.1,
                lw=0.85,
                capsize=2,
                capthick=0.85,
                color=RED,
            )
            for pos, label, data, col in [
                (145, "Coarse grid", raw, BLUE),
                (167, "Dual TCN", corr, RED),
            ]:
                tx(pos, 91.5, label, 8.4, "center", True)
                for j, num in enumerate(data):
                    tx(pos, 95 + (j + 0.5) * 6.5, f"{num:.3f}", 8.3, "center", color=col)
    save(fig, 8)


def fig9():
    d = arr(2)
    fig, axis, tx, head = page(129)
    for i, r in enumerate(R):
        y = 8 + 64 * i
        unit = ["psi", "bar"][i]
        values = d[r + "all"][:, :, 0]
        raw = values[:, 0]
        corr = values[:, 1:].mean(1)
        g = raw - corr
        n = len(g)
        lo, hi = d[r + "ci"][:, 0]
        assert np.all(g > 0)
        head(14, y - 4, "ac"[i], r + "    Paired errors")
        head(104, y - 4, "bd"[i], f"MAE reduction    {n}/{n} schedules improved")
        a = axis(14, y, 64, 46, False)
        a.set(
            xticks=[0, 1],
            xticklabels=["Coarse grid", "Dual TCN"],
            xlim=(-0.39, 1.39),
            ylim=(0, [335, 4.8][i]),
            ylabel="ORAT MAE (" + unit + ")",
        )
        for u, v in zip(raw, corr):
            a.plot([0, 1], [u, v], color="#9A9A9A", lw=0.44, alpha=0.68, zorder=1)
        for j, (seq, col) in enumerate([(raw, BLUE), (corr, RED)]):
            a.scatter(
                np.full(n, j),
                seq,
                marker="s" if not j else "o",
                s=10,
                c=col,
                ec="white",
                lw=0.25,
                zorder=3,
            )
            a.boxplot(
                seq,
                positions=[-0.2 if not j else 1.2],
                widths=0.17,
                manage_ticks=False,
                showfliers=False,
                whis=(0, 100),
                patch_artist=True,
                boxprops=dict(fc="white", ec=col, lw=0.9),
                medianprops=dict(color=col, lw=1.3),
                whiskerprops=dict(color=col, lw=0.85),
                capprops=dict(color=col, lw=0.85),
            )
        b = axis(104, y, 72, 46)
        lim = [(180, 270), (1.3, 4.1)][i]
        b.set(
            xlim=lim,
            ylim=(-3, 104),
            yticks=[0, 25, 50, 75, 100],
            xticks=[180, 200, 220, 240, 260] if not i else [1.5, 2, 2.5, 3, 3.5, 4],
            ylabel="Cumulative share (%)",
            xlabel="Paired MAE reduction (" + unit + ")",
        )
        b.axvspan(lo, hi, color=PALE, alpha=0.65, lw=0)
        b.axvline(g.mean(), color=RED, ls=DASH, lw=1.1)
        s = np.sort(g)
        ys = np.arange(1, n + 1) * 100 / n
        b.step(np.r_[lim[0], s, lim[1]], np.r_[0, ys, 100], where="post", color=INK, lw=0.83)
        b.scatter(s, ys, s=7.5, color=INK, lw=0.2, ec="white", zorder=3)
        digs = [2, 3][i]
        b.text(
            0.038,
            0.945,
            f"Mean  {g.mean():.{digs}f}",
            transform=b.transAxes,
            va="top",
            fontsize=8.2,
        )
        b.text(
            0.038,
            0.835,
            f"95% CI  [{lo:.{digs}f}, {hi:.{digs}f}]",
            transform=b.transAxes,
            va="top",
            fontsize=7.8,
        )
    save(fig, 9)


def fig10():
    d = arr(3)
    fig, axis, tx, head = page(142)
    for i, r in enumerate(R):
        x = 17 + 86 * i
        case, well = d[r + "ij"]
        p = d[r + "p"]
        m = d[r + "modes"][case, :, well]
        prob = d[r + "prob"]
        n = p.shape[1]
        day = np.arange(1, n + 1)
        onset = day[m[0] == 2][0]
        assert onset == [443, 61][i] and np.array_equal(prob >= 0.5, m[2:] == 2)
        head(x, 4, "ab"[i], f"{r}    {d[r + 'cases'][case]} / {d[r + 'wells'][well]}")
        a = axis(x, 9, 72, 42)
        b = axis(x, 57, 72, 31)
        c = axis(x, 96, 72, 27, False)
        for t in [a, b, c]:
            t.set(xlim=(0, n), xticks=np.arange(0, n + 1, 30 if i else 150))
            t.axvline(onset, color=INK, ls=(0, (2, 2)), lw=0.7, zorder=7)
            if t is not c:
                t.tick_params(axis="x", labelbottom=False)
        curve(a, day, p)
        a.set(
            ylim=[(800, 3600), (55, 115)][i],
            yticks=[[1000, 1500, 2000, 2500, 3000, 3500], [60, 75, 90, 105]][i],
            ylabel="BHP (bara)" if i else "BHP (psia)",
        )
        a.text(
            0.97,
            0.94,
            "First fine-grid BHP control",
            transform=a.transAxes,
            ha="right",
            va="top",
            fontsize=7.6,
        )
        a.text(
            0.97, 0.84, f"Day {onset}", transform=a.transAxes, ha="right", va="top", fontsize=7.8
        )
        if i == 0:
            legend(a, curve_key(), loc="upper right", size=7.1, bbox_to_anchor=(0.995, 0.78))
        else:
            arrow(a, "Day 66", (66, p[1, 65]), (87, 78))
        b.set(ylim=(-0.085, 1.085), yticks=[0, 0.5, 1], ylabel="BHP-control probability")
        b.axhline(0.5, color=INK, lw=0.7, ls=DASH, zorder=1)
        for j, (col, style) in enumerate(
            [(RED, "-"), ("#444444", (0, (3.4, 2.1))), ("#B45B65", (0, (1, 1.4)))]
        ):
            b.stairs(
                prob[j],
                np.arange(n + 1) - 0.5,
                baseline=None,
                color=col,
                ls=style,
                lw=[1.12, 1, 0.98][j],
                zorder=4 + j,
            )
        if i == 0:
            arrow(b, "Day 342", (342, prob[1, 341]), (187, 0.74))
        else:
            legend(
                b,
                [
                    line(RED, "Seed 17"),
                    line("#444444", "Seed 29", (0, (3.4, 2.1))),
                    line("#B45B65", "Seed 43", (0, (1, 1.4))),
                    line(INK, "Threshold (0.5)", DASH),
                ],
                loc="center right",
                size=7.1,
                bbox_to_anchor=(0.985, 0.273),
            )
        c.set(
            yticks=np.arange(5),
            yticklabels=["Fine grid", "Coarse", "TCN 17", "TCN 29", "TCN 43"],
            ylim=(4.55, -0.55),
            xlabel="Time (d)",
        )
        c.tick_params(axis="y", labelsize=7.6, pad=2, length=0)
        for row, v in enumerate(m):
            edges = np.r_[0, np.flatnonzero(np.diff(v)) + 1, n]
            for left, right in zip(edges[:-1], edges[1:]):
                c.add_patch(
                    Rectangle(
                        (left + 0.5, row - 0.41),
                        right - left,
                        0.82,
                        fc=["#DCE6F4", "#213E68"][v[left] - 1],
                        lw=0,
                    )
                )
        # Stamp the first sustained switch inside the dark mode bars.
        # The isolated, one-day alarm in seed 29 is marked on the probability plot.
        for row, seq in enumerate(m):
            entries = day[(seq == 2) & np.r_[True, seq[:-1] != 2]]
            exit_days = day[(seq == 1) & np.r_[False, seq[:-1] == 2]]
            first = next(t for t in entries if (seq[t - 1 : t + 1] == 2).all())
            assert first == ([443, 544, 491, 436, 499] if not i else [61, 66, 61, 61, 61])[row]
            if not i:
                assert 761 in exit_days
                c.text(
                    first + 16,
                    row,
                    str(first),
                    ha="left",
                    va="center",
                    fontsize=7.25,
                    color="white",
                    zorder=8,
                )
                c.text(
                    761 - 13,
                    row,
                    "761",
                    ha="right",
                    va="center",
                    fontsize=7.25,
                    color="white",
                    zorder=8,
                )
                for t in entries[entries > 761]:
                    c.text(
                        (t + n + 1) / 2,
                        row,
                        str(t),
                        ha="center",
                        va="center",
                        fontsize=6.9,
                        color="white",
                        zorder=8,
                    )
            else:
                c.text(
                    first + 5,
                    row,
                    str(first),
                    ha="left",
                    va="center",
                    fontsize=7.25,
                    color="white",
                    zorder=8,
                )
    fig.legend(
        handles=[
            Patch(fc="#DCE6F4", label="Oil-rate control (ORAT)"),
            Patch(fc="#213E68", label="BHP control"),
        ],
        loc="center",
        bbox_to_anchor=(0.5, 1 - 137 / 142),
        ncol=2,
        fontsize=8,
    )
    save(fig, 10)


def fig11():
    d = arr(3)
    fig, axis, tx, head = page(144)
    all_rates = []
    for i, r in enumerate(R):
        y = [8, 46][i]
        n = 2 + i
        labels = ["ORAT", "BHP", "LRAT"][:n]
        head(3, y - 4, "ab"[i], r + "    " + ["64", "32"][i] + " test schedules")
        tx(176, y - 4, "Predicted mode   (row %)", 8.15, "right")
        mats = d[r + "mat"]
        counts = np.array([mats[:, 0].sum(0), mats[:, 1:].sum((0, 1))])[:, :n, :n]
        ref = counts[0].sum(1)
        assert np.array_equal(ref * 3, counts[1].sum(1))
        tx(3, y + 4, "Fine grid", 8.4, bold=True)
        tx(3, y + 8, "Well-days", 7.65)
        for q, lab in enumerate(labels):
            mid = y + 11 + 9.6 * (q + 0.5)
            tx(3, mid - 1.65, lab, 8.2, bold=True)
            tx(3, mid + 1.65, f"{ref[q]:,}", 7.7)
        for j, method in enumerate(["Coarse grid", "Dual TCN"]):
            x = 26 + 77 * j
            col = [BLUE, RED][j]
            tx(x + 35.5, y + 1.5, method, 8.8, "center", True, color=col)
            a = axis(x, y + 11, 71, n * 9.6, False)
            a.set(xlim=(0, n), ylim=(n, 0), xticks=[], yticks=[])
            for q, lab in enumerate(labels):
                tx(x + 71 * (q + 0.5) / n, y + 7.4, lab, 8.15, "center")
            for row in range(n):
                for colid in range(n):
                    v = counts[j, row, colid] * 100 / counts[j, row].sum()
                    bg = ["#E0EAF6", "#FAE4E3"][j] if row == colid else "white"
                    a.add_patch(Rectangle((colid, row), 1, 1, fc=bg, ec="black", lw=0.48))
                    a.text(
                        colid + 0.5,
                        row + 0.5,
                        "0" if v == 0 else ("100" if v == 100 else f"{v:.3f}"),
                        ha="center",
                        va="center",
                        fontsize=8.6,
                        fontweight="bold" if row != colid and v > 0 else "normal",
                    )
        modes = d[r + "modes"]
        fine = modes[:, 0, None]
        pred = modes[:, 1:]
        true = fine == 2
        neg = ~true

        def rate(x, pos):
            return 100 * x.sum((2, 3)) / pos.sum((2, 3))

        rates = np.stack(
            [
                rate(true & (pred != 2), true),
                rate(neg & (pred == 2), neg),
                100 * (pred != fine).mean((2, 3)),
                100 * d[r + "conflict"].mean((2, 3)),
            ],
            axis=-1,
        )
        v = np.stack([rates[:, 0], rates[:, 1:].mean(1)], axis=1)
        delta = v[:, 0] - v[:, 1]
        outcomes = np.stack([(delta > 0).sum(0), (delta == 0).sum(0), (delta < 0).sum(0)], axis=1)
        assert np.array_equal(
            outcomes,
            csv(3, "paired_counts").query("reservoir==@r")[["lower", "equal", "higher"]].values,
        )
        np.testing.assert_allclose(
            v.mean(0), csv(3, "Table3").query("reservoir==@r").iloc[:, 2:].values
        )
        all_rates.append((v.mean(0), outcomes))
    head(3, 91, "c", "Change in error rates by schedule")
    fig.legend(
        handles=[
            Patch(fc=BLUE, label="Lower"),
            Patch(fc="#E6E6E6", ec="black", lw=0.4, label="Unchanged"),
            Patch(fc=RED, label="Higher"),
        ],
        loc="center",
        bbox_to_anchor=(0.785, 1 - 91 / 144),
        fontsize=8,
        ncol=3,
    )
    for i, r in enumerate(R):
        x = 3 + 90 * i
        values, changes = all_rates[i]
        tx(x, 98, r, 8.7, bold=True)
        tx(x + 37, 98, "Coarse → TCN (%)", 7.65, "center")
        tx(x + 69, 98, "Schedules", 7.65, "center")
        a = axis(x + 53, 102, 32, 32, False)
        n = [64, 32][i]
        a.set(xlim=(0, n), ylim=(3.5, -0.5), yticks=[], xticks=[0, n // 2, n])
        for j, lab in enumerate(["Miss", "False alarm", "Mismatch", "Conflict"]):
            y = 106 + 8 * j
            tx(x, y, lab, 8.3)
            tx(x + 34, y, f"{values[0, j]:.3f}", 8, "right", color=BLUE)
            tx(x + 37, y, "→", 8, "center")
            tx(x + 40, y, f"{values[1, j]:.3f}", 8, color=RED)
            left = 0
            for num, col in zip(changes[j], [BLUE, "#E6E6E6", RED]):
                if num == 0:
                    continue
                a.barh(j, num, left=left, height=0.64, color=col, edgecolor=INK, lw=0.36)
                if num / n > 0.058:
                    a.text(
                        left + num / 2,
                        j,
                        str(num),
                        ha="center",
                        va="center",
                        fontsize=7.65,
                        color=INK if col == "#E6E6E6" else "white",
                    )
                left += num
    save(fig, 11)


def fig12():
    q = csv(4, "learning_curve")
    fig, axis, tx, head = page(121)
    for row, sp in enumerate(["test", "validation"]):
        for col, r in enumerate(R):
            x = 15 + 89 * col
            y = 12 + 58 * row
            sub = q[(q.reservoir == r) & (q.split == sp)]
            main = sub[sub.step == "final"]
            unit = ["psi", "bar"][col]
            base = main.coarse.iloc[0]
            head(
                x,
                y - 8,
                "abcd"[row * 2 + col],
                r + "    " + ["Independent test", "Validation"][row],
            )
            tx(
                x,
                y - 3.7,
                f"{main.n_cases.iloc[0]} schedules    Coarse grid  {base:.{2 + col}f} {unit}",
                8,
            )
            a = axis(x, y, 72, 39)
            a.set_xscale("log", base=2)
            budgets = main.budget.to_numpy()
            assert np.all(budgets[1:] == budgets[:-1] * 2)
            a.set(
                xlim=(budgets[0] / 2**0.35, budgets[-1] * 2**0.35),
                xticks=budgets,
                xticklabels=main.budget.astype(str),
                ylabel="ORAT BHP MAE (" + unit + ")",
                xlabel="Training schedules (×2 per step)",
            )
            a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
            if col:
                a.set(
                    ylim=(0.66, 1.09) if row else (0.65, 0.96),
                    yticks=[0.7, 0.8, 0.9, 1.0] if row else [0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
                )
                a.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))
            else:
                a.set(ylim=(37, 78), yticks=[40, 50, 60, 70])
            for tag in ["600", "final"] if row else ["final"]:
                z = sub[sub.step == tag]
                m = z["mean"].to_numpy()
                assert np.allclose(z[["seed17", "seed29", "seed43"]].mean(axis=1), m)
                c = RED if tag == "final" else "#414141"
                a.errorbar(
                    z.budget.to_numpy(),
                    m,
                    yerr=[m - z.low.to_numpy(), z.high.to_numpy() - m],
                    marker="o" if tag == "final" else "s",
                    mfc=c if tag == "final" else "white",
                    mec=c,
                    color=c,
                    ls="-" if tag == "final" else DASH,
                    lw=1.2,
                    ms=4.4,
                    capsize=2.6,
                    capthick=0.8,
                    elinewidth=0.86,
                )
            if not row:
                for j, v in enumerate(main.itertuples()):
                    top = (j != 0) if not col else j in (1, 2)
                    a.annotate(
                        f"{v.mean:.{2 + col}f}",
                        (v.budget, v.high if top else v.low),
                        xytext=(0, 4 if top else -4),
                        textcoords="offset points",
                        ha="center",
                        va="bottom" if top else "top",
                        fontsize=7.6,
                    )
            elif not col:
                legend(
                    a,
                    [
                        mark(RED, "Epoch 30", "o", False, "-"),
                        mark("#414141", "600 updates", "s", True, DASH),
                    ],
                    loc="lower left",
                    size=7.6,
                )
            else:
                a.text(
                    0.04,
                    0.945,
                    "Mean and range across 3 seeds",
                    transform=a.transAxes,
                    va="top",
                    fontsize=7.7,
                )
    save(fig, 12)


def fig13():
    seed = csv(5, "seeds")
    mean = csv(5, "table4")
    fig, axis, tx, head = page(133)

    def panel(x, y, w, h, lim, ticks, detail=False):
        a = axis(x, y, w, h, False)
        ids = np.arange(1 if detail else 0, 5)
        a.set(
            xlim=lim,
            xticks=ticks,
            ylim=(4.5, 0.5 if detail else -0.5),
            yticks=ids,
            yticklabels=list("BCDE" if detail else "ABCDE"),
        )
        a.tick_params(axis="y", pad=3)
        return a

    def pt(a, m, y, key, col, marker):
        vals = seed[(seed.reservoir == r) & (seed.method == m)][key].to_numpy()
        avg = mean[(mean.reservoir == r) & (mean.method == m)][key].iloc[0]
        assert np.isclose(vals.mean(), avg)
        assert vals.min() >= a.get_xlim()[0] and vals.max() <= a.get_xlim()[1]
        if len(vals) > 1:
            a.errorbar(
                avg,
                y,
                xerr=[[avg - vals.min()], [vals.max() - avg]],
                fmt="none",
                ecolor=col,
                capsize=2.2,
                lw=1.03,
                capthick=0.86,
            )
        a.plot(
            avg,
            y,
            marker=marker,
            mfc="white" if m == "A" else col,
            mec=col,
            mew=0.85,
            ms=4.05,
            zorder=4,
        )

    for i, r in enumerate(R):
        x = 9 + 90 * i
        unit = ["psi", "bar"][i]
        head(x, 4, "ab"[i], r + "    ORAT BHP MAE (" + unit + ")")
        tx(x + 16.5, 10, "All methods", 8, "center")
        tx(x + 60, 10, "Detail of B–E", 8, "center")
        full = panel(
            x, 14, 33, 38, (0, 4 if i else 300), [0, 1, 2, 3, 4] if i else [0, 100, 200, 300]
        )
        zoom = panel(
            x + 43,
            14,
            34,
            38,
            (0.69, 0.85) if i else (35, 80),
            [0.70, 0.74, 0.78, 0.82] if i else [40, 50, 60, 70],
            True,
        )
        if i:
            zoom.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))
        head(x, 73, "cd"[i], r + "    Well-control errors")
        rates = panel(
            x,
            78,
            77,
            44,
            (-0.35, 20) if i else (-1, 83),
            [0, 5, 10, 15, 20] if i else [0, 20, 40, 60, 80],
        )
        rates.set_xlabel("Error rate (%)")
        for j, m in enumerate("ABCDE"):
            pt(full, m, j, "orat_mae", BLUE if not j else RED if j == 4 else INK, "o")
            if j:
                pt(zoom, m, j, "orat_mae", RED if j == 4 else INK, "o")
            pt(rates, m, j - 0.16, "main_miss_pct", RED, "s")
            pt(rates, m, j + 0.16, "main_mismatch_pct", BLUE, "D")
    handles = [
        mark(RED, "BHP-control miss rate", "s"),
        mark(BLUE, "Mode mismatch", "D"),
        rates.errorbar(
            [], [], xerr=1, fmt="none", color="black", capsize=2, lw=0.9, label="Range across seeds"
        ),
    ]
    fig.legend(
        handles=handles, loc="center", bbox_to_anchor=(0.5, 1 - 64 / 133), ncol=3, fontsize=8.2
    )
    save(fig, 13)


def fig14():
    data = csv(6, "case_times")
    parts = csv(6, "components")
    table = csv(6, "table5")
    fig, axis, tx, head = page(128)
    fig.legend(
        handles=[
            mark(INK, "Non-first schedule", "o", False, size=3.2),
            mark(INK, "First in batch", "D", True),
            mark(INK, "Mean excluding batch starts", "|", size=8),
        ],
        loc="center",
        bbox_to_anchor=(0.5, 1 - 4 / 128),
        ncol=3,
        fontsize=8.3,
    )
    for i, r in enumerate(R):
        x = 90 * i
        d = data[data.reservoir == r]
        head(x + 3, 12, "ab"[i], f"{r}    {len(d)} test schedules")
        tx(x + 82, 12, "Mean (s)", 8, "center", True)
        a = axis(x + 20, 17, 55, 34, False)
        upper = [100, 160][i]
        a.set(
            xticks=np.linspace(0, upper, 5, dtype=int),
            xlim=(0, upper),
            yticks=[0, 1, 2],
            yticklabels=["Fine grid", "Coarse grid", "Dual TCN"],
            ylim=(2.5, -0.5),
            xlabel="Time per schedule (s)",
        )
        for j, (key, col) in enumerate(
            zip(["fine_wall_s", "coarse_wall_s", "online_s"], [INK, BLUE, RED])
        ):
            ys = d[~d.cold][key].sort_values().to_numpy()
            offsets = (np.arange(len(ys)) * 0.61803398875 % 1 - 0.5) * 0.6
            a.scatter(ys, j + offsets, s=9, c=col, alpha=0.61, edgecolors="none", zorder=3)
            avg = ys.mean()
            assert np.isclose(
                avg, table.query("reservoir==@r")[["fine_s", "coarse_s", "online_s"][j]].iloc[0]
            )
            a.vlines(avg, j - 0.37, j + 0.37, color="white", lw=2.5, zorder=4)
            a.vlines(avg, j - 0.37, j + 0.37, color=col, lw=1.15, zorder=5)
            cold = np.sort(d[d.cold][key].to_numpy())
            shift = np.array([-0.25, 0.22, 0]) if len(cold) == 3 else np.zeros(1)
            a.scatter(
                cold,
                j + shift,
                s=19,
                marker="D",
                facecolor="white",
                edgecolor=col,
                lw=0.88,
                zorder=6,
            )
            tx(x + 82, 17 + (j + 0.5) * 34 / 3, f"{avg:.2f}", 8.5, "center", color=col)
    head(3, 67, "c", "Mean online time by stage")
    tx(154, 67, "Share of online time", 8.4, "center", True)
    a = axis(41, 78, 85, 39, False)
    a.set_xscale("log")
    a.set_xlim(0.001, 100)
    a.set_xticks([0.001, 0.01, 0.1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
    a.set(
        yticks=np.arange(4),
        yticklabels=[
            "Coarse-grid solve",
            "Other coarse-grid work",
            "Features and scaling",
            "Dual TCN and BHP rule",
        ],
        ylim=(3.5, -0.5),
        xlabel="Mean time per schedule (s, log scale)",
    )
    a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    fig.legend(
        handles=[mark(RED, "SPE9"), mark(BLUE, "Norne", "D", True)],
        loc="center",
        bbox_to_anchor=(0.49, 1 - 67 / 128),
        ncol=2,
        fontsize=8.25,
    )
    for i, (r, col, marker) in enumerate([("SPE9", RED, "o"), ("Norne", BLUE, "D")]):
        xx = [142, 166][i]
        tx(xx, 74, r, 8.35, "center", True)
        for j, row in enumerate(parts[parts.reservoir == r].itertuples()):
            assert 0.001 < row.mean_s < 100
            a.plot(
                row.mean_s,
                j + [-0.155, 0.155][i],
                marker=marker,
                ls="",
                ms=4.9,
                mew=0.9,
                mec=col,
                mfc="white" if i else col,
            )
            pc = row.percent_online
            tx(
                xx,
                78 + (j + 0.5) * 39 / 4,
                f"{pc:.{3 if pc < 1 else 2}f}%",
                8.2,
                "center",
                color=col,
            )
    save(fig, 14)


def fig15():
    data = csv(7, "schedule_risk")
    stats = csv(7, "screening")
    fig, axis, tx, head = page(161)
    names = ["Coarse", "TCN 17", "TCN 29", "TCN 43"]
    styles = [
        ("o", BLUE, True, 4.2),
        ("o", RED, False, 3.6),
        ("^", RED, True, 4.2),
        ("+", INK, True, 4.6),
    ]
    hs = [
        mark(c, label, m, un, size=ms)
        for (m, c, un, ms), label in zip(styles, ["Coarse grid", "Seed 17", "Seed 29", "Seed 43"])
    ]
    fig.legend(
        handles=hs + [line(INK, "1:1 line", DASH, 0.8)],
        loc="center",
        bbox_to_anchor=(0.5, 1 - 4 / 161),
        ncol=5,
        fontsize=8.1,
    )
    for i, r in enumerate(R):
        df = data[data.reservoir == r]
        table = stats[stats.reservoir == r].set_index("method")
        n = int(table.n.iloc[0])
        k = n // 4
        x = 15 + 89 * i
        head(x, 11.5, "ab"[i], f"{r}    {n} test schedules")
        a = axis(x, 16, 70, 54)
        lo, hi, ticks = (12, 35, [15, 20, 25, 30, 35]) if not i else (9, 23, [10, 13, 16, 19, 22])
        a.set(
            xlim=(lo, hi),
            ylim=(lo, hi),
            xticks=ticks,
            yticks=ticks,
            ylabel="Predicted BHP-control share (%)",
            xlabel="Fine-grid BHP-control share (%)",
        )
        a.plot([lo, hi], [lo, hi], ls=DASH, color=INK, lw=0.78, zorder=1)
        for j, (m, c, un, ms) in enumerate(styles):
            v = df[df.method == names[j]]
            assert (
                len(v) == n and v.ref_pct.between(lo, hi).all() and v.pred_pct.between(lo, hi).all()
            )
            a.plot(
                v.ref_pct,
                v.pred_pct,
                ls="",
                marker=m,
                ms=ms,
                mec=c,
                mew=0.83 if m != "+" else 1,
                mfc="none" if un else c,
                zorder=2 + j,
            )
        left = df[df.reference].drop_duplicates("case").sort_values(["n_bhp", "case"]).case.tolist()
        right = df[df.extra].drop_duplicates("case").sort_values(["n_bhp", "case"]).case.tolist()
        assert len(left) == k
        y = 92 + 36 * i
        head(3, y, "cd"[i], f"{r}    {k} shortlisted schedules")
        for xx, label in [
            (55, "Fine-grid lowest 25%"),
            (110, "Outside lowest 25%"),
            (139, "ρ"),
            (154, "Hits"),
            (171, "Hit rate"),
        ]:
            tx(xx, y + 6.8, label, 8.2, "center", True)
        for x0, w, ids in [(18, 74, left), (95, 30, right)]:
            panel = axis(x0, y + 13, w, 19, False)
            panel.set(
                xlim=(-0.5, len(ids) - 0.5),
                ylim=(3.5, -0.5),
                yticks=[],
                xticks=np.arange(len(ids)),
                xticklabels=[name[1:] if not i else name for name in ids],
            )
            panel.tick_params(
                axis="x", labeltop=True, labelbottom=False, labelsize=7.4, pad=1.9, length=0
            )
            for j, who in enumerate(names):
                for t, name in enumerate(ids):
                    record = df[(df.case == name) & (df.method == who)].iloc[0]
                    shape, col, fill = (
                        ("o", RED, RED)
                        if record.hit
                        else (
                            ("s", BLUE, BLUE)
                            if record.extra
                            else ("o", INK, "white")
                            if record.reference
                            else (".", "#999999", "#999999")
                        )
                    )
                    panel.plot(
                        t,
                        j,
                        ls="",
                        marker=shape,
                        ms=4.45 if record.selected else 4,
                        mew=0.75,
                        mec=col,
                        mfc=fill,
                    )
        for j, who in enumerate(names):
            yy = y + 13 + (j + 0.5) * 19 / 4
            tx(16, yy, who.replace("TCN", "Seed"), 7.9, "right")
            s = table.loc[who]
            for xx, val in [
                (139, f"{s.rho:.4f}"),
                (154, f"{int(s.hits)}/{k}"),
                (171, f"{s.hit_pct:g}%"),
            ]:
                tx(xx, yy, val, 8.1, "center")
    fig.legend(
        handles=[
            mark(RED, "Hit"),
            mark(INK, "Missed", "o", True),
            mark(BLUE, "False selection", "s"),
            mark("#999999", "Correct rejection", "."),
        ],
        loc="center",
        bbox_to_anchor=(0.5, 1 - 83 / 161),
        ncol=4,
        fontsize=8,
    )
    save(fig, 15)


def run():
    for n in map(int, sys.argv[1:]):
        globals()["fig" + str(n)]()


if __name__ == "__main__":
    run()
