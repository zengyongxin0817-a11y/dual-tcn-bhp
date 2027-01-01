"""Review graphics for the online workflow, causal fusion and reservoir geometry."""

from pathlib import Path
import os
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.font_manager import fontManager
from matplotlib import patheffects as pe
import fitz

ROOT = Path(__file__).resolve().parents[1] / "work/figures"
G = np.load(ROOT / "chapter03_1" / "inputs.npz")
assert 4 * (16 * 16 * 3 + 16) + 16 + 1 == 3153
WIDTH = 180
FONT = "Times New Roman"
for name in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
    fontManager.addfont(str(Path(os.environ["BHP_FONT_DIR"]) / name))
mpl.rcParams.update(
    {
        "font.family": FONT,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": FONT + ":italic",
        "mathtext.bf": FONT + ":bold",
        "mathtext.default": "it",
        "font.size": 8.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.grid": False,
        "axes.linewidth": 0.78,
        "axes.edgecolor": "black",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "path.simplify": False,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    }
)
BLUE = "#174FA5"
RED = "#A01B28"
BLACK = "black"
DASH = (0, (4.4, 2.5))
AZURE = "#E4EFFA"
PINK = "#F9E6E5"
CREAM = "#FCF2D9"
GOLD = "#BB571A"


def page(h):
    global H, fig, base
    H = h
    fig = plt.figure(figsize=(WIDTH / 25.4, h / 25.4))
    base = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(H, 0))
    base.axis("off")


def ax(x, y, w, h):
    a = fig.add_axes([x / WIDTH, 1 - (y + h) / H, w / WIDTH, h / H])
    a.tick_params(
        top=True, right=True, direction="in", length=2.7, width=0.65, labelsize=7.65, pad=2
    )
    return a


def txt(x, y, t, sz=8, ha="center", b=False, c=BLACK, **kwargs):
    return base.text(
        x,
        y,
        t,
        ha=ha,
        va="center",
        fontsize=sz,
        weight="bold" if b else "normal",
        color=c,
        zorder=11,
        **kwargs,
    )


def trace(points, lw=0.75, c=BLACK, z=4, ls="-"):
    base.plot(*zip(*points), lw=lw, color=c, zorder=z, ls=ls)


def arrow(*pts, lw=0.8, c=BLACK, size=7):
    if len(pts) > 2:
        trace(pts[:-1], lw, c)
    base.add_patch(
        FancyArrowPatch(
            pts[-2],
            pts[-1],
            arrowstyle="-|>",
            mutation_scale=size,
            shrinkA=0,
            shrinkB=0,
            lw=lw,
            color=c,
            zorder=7,
        )
    )


def rect(x, y, w, h, fc="white", ec=BLACK, lw=0.7, z=1):
    base.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=lw, zorder=z))


def colorbar(x, y, w, h, cmap, norm, ticks, labels=None, size=7.5):
    a = ax(x, y, w, h)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=a, orientation="horizontal")
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.set_ticks(ticks, labels=labels if labels else [f"{v:g}" for v in ticks])
    cb.ax.minorticks_off()
    cb.ax.tick_params(top=False, length=2.5, pad=1.6, labelsize=size)
    cb.outline.set_linewidth(0.65)


def save(n):
    name = ROOT / f"Fig{n:02d}"
    fig.savefig(name.with_suffix(".pdf"), metadata={"Title": f"Figure {n}"})
    fig.savefig(name.with_suffix(".png"), dpi=600)
    plt.close(fig)
    with fitz.open(name.with_suffix(".pdf")) as pdf:
        p = pdf[0]
        print(
            n,
            [(f[3]) for f in p.get_fonts()],
            len(p.get_images()),
            "images",
            len(p.get_drawings()),
            "paths",
        )
        print(
            "Outside:",
            [w[:5] for w in p.get_text("words") if not p.rect.contains(fitz.Rect(w[:4]))],
        )
        p.get_pixmap(matrix=fitz.Matrix(2.2, 2.2)).save(ROOT / f"proof{n}.png")


PERM = LinearSegmentedColormap.from_list(
    "kx",
    ["#183B6A", "#2C74A0", "#83BCC2", "#E2E3C9", "#F5D186", "#DE914D", "#9D4228", "#5D1E22"],
    512,
)


def field(res):
    names = ["v", "ijk", "perm", "block", "wells", "xy"]
    v, ijk, perm, block, wells, xy = [G[res + n] for n in names]
    shift = np.array([455.0, 7319.0]) if res == "Norne" else np.zeros(2)
    v = v.copy()
    v[:, :, :2] -= shift
    xy = xy - shift
    assert np.all(perm > 0) and len(perm) == len(ijk) == len(block)
    assert len(set(block)) == (20429 if res == "Norne" else 2340)
    return v, ijk, perm, block, wells, xy


def exterior(a, v, ijk, colors, nor, theta, elev):
    # The upper roof is the shallowest active cell at each column.
    # Side faces are restricted to exposed (i,j) boundaries facing the viewer.
    p = np.deg2rad(theta)
    e = np.deg2rad(elev)
    co, si = np.cos(p), np.sin(p)
    u = v - v.min((0, 1))
    u[:, :, 2] *= 2 if nor else 1
    transform = np.array(
        [
            [co, -si, 0],
            [si * np.sin(e), co * np.sin(e), -np.cos(e)],
            [-si * np.cos(e), -co * np.cos(e), -np.sin(e)],
        ]
    )
    pr = u @ transform.T
    grid = np.zeros(ijk.max(0) + 2, bool)
    grid[tuple(ijk.T)] = True
    key = ijk[:, 0] + (ijk[:, 0].max() + 1) * ijk[:, 1]
    low = np.full(key.max() + 1, 10000)
    np.minimum.at(low, key, ijk[:, 2])
    roof = np.flatnonzero(ijk[:, 2] == low[key])
    assert len(roof) == len(np.unique(key))
    cells = [roof]
    faces = [pr[roof, :4]]
    is_side = [np.zeros(len(roof), bool)]
    for dx, dy, ring in [
        (0, -1, [0, 1, 5, 4]),
        (1, 0, [1, 2, 6, 5]),
        (0, 1, [2, 3, 7, 6]),
        (-1, 0, [3, 0, 4, 7]),
    ]:
        sel = np.flatnonzero(~grid[tuple((ijk + [dx, dy, 0]).T)])
        direction = u[sel][:, ring].mean(1) - u[sel].mean(1)
        sel = sel[(direction[:, 0] * si + direction[:, 1] * co) < 0]
        cells.append(sel)
        faces.append(pr[sel][:, ring])
        is_side.append(np.ones(len(sel), bool))
    f = np.concatenate(faces)
    order = np.argsort(f[:, :, 2].mean(1), kind="stable")
    side = np.concatenate(is_side)[order]
    edge = np.tile([0.06, 0.09, 0.14, 0.46 if nor else 0.68], (len(order), 1))
    edge[side, -1] = 0.7
    a.add_collection(
        PolyCollection(
            f[order, :, :2],
            facecolors=colors[np.concatenate(cells)[order]],
            edgecolors=edge,
            linewidths=np.where(side, 0.10 if nor else 0.12, 0.18 if nor else 0.27),
            antialiaseds=True,
        )
    )
    a.autoscale_view()
    a.margins(0.015)
    a.set_aspect("equal")
    a.axis("off")
    # Geometric direction frame, without a nominal scale bar on the tilted view.
    basepoint = np.array([88.0, 61.5]) if nor else np.array([13.0, 61.5])
    for vec, name in zip(transform[:2, :].T, ["x", "y", "Depth"]):
        dv = vec * np.array([1, -1])
        dv = dv / np.linalg.norm(dv) * 6.5
        end = basepoint + dv
        arrow(tuple(basepoint), tuple(end), lw=0.68, size=5)
        txt(*(basepoint + 1.3 * dv), name, 7.7, ha="center")
    return pr, roof


def map_panel(a, v, ijk, block, colors, layer, coarse, nor):
    sel = np.flatnonzero(ijk[:, 2] == layer)
    pol = v[sel, :4, :2]
    keys = ijk[sel, :2]
    if nor:
        other = np.unique(ijk[:, :2], axis=0, return_index=True)[1]
        a.add_collection(
            PolyCollection(
                v[other, :4, :2], facecolors="#DDE1E4", edgecolors="face", lw=0.14, zorder=0
            )
        )
    a.add_collection(
        PolyCollection(pol, facecolors=colors[sel], edgecolors="face", lw=0.12, zorder=1)
    )
    refs = {tuple(k): b for k, b in zip(keys, block[sel])}
    lines = []
    for side, (di, dj) in enumerate([(0, -1), (1, 0), (0, 1), (-1, 0)]):
        ids = np.array(
            [
                t
                for t, (i, j) in enumerate(keys)
                if not coarse or refs.get((i + di, j + dj)) != refs[(i, j)]
            ]
        )
        lines.extend(pol[ids][:, [side, (side + 1) % 4]])
    a.add_collection(
        LineCollection(
            lines,
            colors=(0.05, 0.07, 0.1, 0.84 if coarse else 0.52),
            lw=(0.44 if coarse else 0.23) if not nor else (0.39 if coarse else 0.19),
            zorder=2,
        )
    )
    if nor:
        a.set(xlim=(0, 8.1), ylim=(0, 8.1), xticks=np.arange(0, 9, 2), yticks=np.arange(0, 9, 2))
    else:
        a.set(
            xlim=(-0.035, 2.255),
            ylim=(-0.03, 2.316),
            xticks=np.arange(0, 2.2, 0.5),
            yticks=np.arange(0, 2.2, 0.5),
        )
    a.set_aspect("equal")
    a.set_xlabel("Local x (km)", labelpad=2)
    a.set_ylabel("Local y (km)", labelpad=2)
    a.tick_params(labelsize=8.1)
    return sel


def wells_on_map(a, names, xy, nor, coarse):
    selected = np.isin(names, ["B-2H", "B-3H", "D-2H", "E-2H"] if nor else ["INJE1"])
    a.scatter(
        *xy[~selected].T,
        s=9.5 if nor else 14,
        facecolor="black",
        edgecolor="white",
        lw=0.5,
        zorder=6,
    )
    a.scatter(
        *xy[selected].T,
        s=25 if nor else 23,
        marker="D" if nor else "s",
        facecolor=RED if nor else BLUE,
        edgecolor="white",
        lw=0.67,
        zorder=7,
    )
    if nor:
        to = {"B-2H": (26, -23), "B-3H": (-30, 5), "D-2H": (-22, -27), "E-2H": (-25, 26)}
    else:
        to = {"PRODU10": (-42, -7), "PRODU11": (38, 14)} if coarse else {}
    for nm, off in to.items():
        p = xy[names == nm][0]
        a.annotate(
            nm,
            p,
            xytext=off,
            textcoords="offset points",
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=7.6,
            arrowprops=dict(arrowstyle="-", color="black", lw=0.63, shrinkA=1, shrinkB=3),
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
            zorder=8,
        )


def shared_block(v, ijk, block, colors, names, xy):
    q = np.flatnonzero(block == 366)
    assert len(q) == 4 and np.all(ijk[q, 2] == 3)
    txt(143, 36.5, "Layer 3   /   One C2 block", 8.3, b=True)
    a = ax(130, 41, 26, 26)
    a.add_collection(PolyCollection(v[q, :4, :2], facecolors=colors[q], edgecolors="black", lw=0.6))
    lo = v[q, :4, :2].min((0, 1))
    hi = v[q, :4, :2].max((0, 1))
    a.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xticks=[], yticks=[])
    a.set_aspect("equal")
    for name in ["PRODU10", "PRODU11"]:
        pos = xy[names == name][0]
        assert np.all((lo < pos) & (hi > pos))
        a.plot(*pos, "o", color="black", ms=4.2, mec="white", mew=0.55, zorder=8)
        a.annotate(
            name,
            pos,
            xytext=(0, -12) if name == "PRODU10" else (0, 12),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=7.4,
            path_effects=[pe.withStroke(linewidth=2, foreground="white")],
            zorder=9,
        )


def preserved_cells(v, ijk, block, colors, names, xy):
    # Completion positions in layer 9 are separate from the mean well locations.
    import pandas as pd

    mapfile = ROOT.parent / "norne" / "coarse" / "completion_mapping.csv"
    c = pd.read_csv(mapfile)
    idx = c.loc[c.well == "D-2H", "cell"].to_numpy() - 1
    assert len(idx) == 9 and np.all(ijk[idx, 2] == 9)
    assert np.all(np.bincount(block)[block[idx]] == 1)
    assert np.array_equal(block[idx], c.loc[c.well == "D-2H", "coarse_cell"])
    txt(144, 36.5, "Layer 9   /   D-2H completions", 8.3, b=True)
    a = ax(126, 40, 36, 30)
    center = v[:, :4, :2].mean(1)
    sel = np.flatnonzero(
        (ijk[:, 2] == 9)
        & (center[:, 0] > 0.53)
        & (center[:, 0] < 2.18)
        & (center[:, 1] > 1.35)
        & (center[:, 1] < 2.83)
    )
    assert set(idx) <= set(sel)
    a.add_collection(
        PolyCollection(v[sel, :4, :2], facecolors=colors[sel], edgecolors="#333333", lw=0.29)
    )
    a.add_collection(
        PolyCollection(v[idx, :4, :2], facecolors="none", edgecolors="black", lw=0.84, zorder=3)
    )
    a.scatter(*center[idx].T, s=9, marker="D", fc=RED, ec="white", lw=0.45, zorder=4)
    a.set(xlim=(0.68, 1.96), ylim=(1.5, 2.61), xticks=[], yticks=[])
    a.set_aspect("equal")
    txt(144, 72.6, "9 individually retained cells", 7.8)


def reservoir(n, theta=None, elev=None):
    nor = n == 4
    res = "Norne" if nor else "SPE9"
    layer = 9 if nor else 3
    v, ijk, perm, block, names, xy = field(res)
    norm = LogNorm(perm.min(), perm.max())
    colors = PERM(norm(perm))
    page(167)
    txt(
        3,
        4,
        "(a)   " + ("Norne NOHYST" if nor else "SPE9") + "    Fine-grid exterior",
        9.4,
        "left",
        True,
    )
    txt(106, 4, "Vertical scale " + ("2×" if nor else "1×"), 8.1, "right")
    a = ax(2, 8, 107, 62)
    pr, roof = exterior(
        a,
        v,
        ijk,
        colors,
        nor,
        theta if theta is not None else (-12 if nor else 44),
        elev if elev is not None else (35 if nor else 33),
    )
    if not nor:
        for k, w in zip(names, xy):
            cell = roof[np.argmin(np.linalg.norm(v[roof, :4, :2].mean(1) - w, axis=1))]
            assert np.linalg.norm(v[cell, :4, :2].mean(0) - w) < 1e-6
            u = pr[cell, :4, :2].mean(0)
            a.plot(
                *u,
                ls="none",
                marker="s" if k == "INJE1" else "o",
                ms=4.1 if k == "INJE1" else 2.8,
                mec="white",
                mew=0.46,
                mfc=BLUE if k == "INJE1" else "black",
                zorder=5,
            )
    txt(144, 5, r"Horizontal permeability $k_x$ (mD)", 8.8, b=True)
    ticks = [1, 10, 100, 1000] if nor else [0.01, 0.1, 1, 10, 100, 1000, 10000]
    colorbar(113, 10.4, 61, 3.8, PERM, norm, ticks, size=7.3)
    txt(144, 21.7, "Logarithmic scale", 7.6)
    for j, (marker, col, label) in enumerate(
        [
            ("o", BLACK, "Other wells (32)" if nor else "Producers (25)"),
            (
                "D" if nor else "s",
                RED if nor else BLUE,
                "Target producers (4)" if nor else "Water injector (1)",
            ),
        ]
    ):
        x = 113 + 30 * j
        base.plot(x, 27, marker=marker, ms=4.8, mfc=col, mec="black", mew=0.45, zorder=8)
        txt(x + 2.5, 27, label, 7.6, "left")
    if nor:
        preserved_cells(v, ijk, block, colors, names, xy)
        rect(24, 70.2, 3.1, 3.1, "#DDE1E4", lw=0.5)
        txt(29, 71.8, "Active in other layers only", 7.8, "left")
    else:
        shared_block(v, ijk, block, colors, names, xy)
    for j in range(2):
        x = 13 + 88 * j
        label = "Fine grid" if not j else "Coarse blocks" if nor else "C2 blocks"
        total = len(v) if not j else len(set(block))
        txt(
            x,
            79,
            "(" + "bc"[j] + ")   " + label + "    /    Layer " + str(layer),
            9.2,
            "left",
            True,
        )
        txt(x + 73, 79, f"{total:,} active cells", 8, "right")
        a = ax(x, 84, 73, 73)
        map_panel(a, v, ijk, block, colors, layer, j, nor)
        wells_on_map(a, names, xy, nor, j)
    save(n)


if __name__ == "__main__":
    reservoir(3)
    reservoir(4)
