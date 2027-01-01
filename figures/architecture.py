"""Final architecture and causal fusion figures."""

from pathlib import Path
import os
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyArrowPatch
from matplotlib.collections import PolyCollection
from matplotlib.font_manager import fontManager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import fitz

root = Path(__file__).resolve().parents[1] / "work/figures"
figs = root
source = np.load(root / "SPE9_Y01_PRODU2.npz")
X = source["sequence"]
Z = source["layers"][-1]
W = source["wi"]
U = source["well"][-1]
assert X.shape == (31, 16) and Z.shape == (3, 9) and U.shape == (7,)
assert np.allclose(W @ Z, X[-1, :9], atol=1e-6)
assert np.allclose(X[-1, 9:], U, atol=1e-6)
dilations = (1, 2, 4, 8)
lag = {0}
receptive = [1]
for d in dilations:
    lag = {v + d * i for v in lag for i in range(3)}
    receptive.append(len(lag))
assert lag == set(range(31)) and receptive == [1, 3, 7, 15, 31]
for name in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
    fontManager.addfont(str(Path(os.environ["BHP_FONT_DIR"]) / name))
FONT = "Times New Roman"
mpl.rcParams.update(
    {
        "font.family": FONT,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": FONT + ":italic",
        "mathtext.bf": FONT + ":bold",
        "font.size": 9,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "path.simplify": False,
    }
)
INK = "black"
BL = "#DCEAF4"
ROSE = "#F5E2DF"
CH = "#F8F1DF"
STONE = "#F2F3F3"
BLUE = "#2C618A"
RED = "#9C3E43"
OCHRE = "#B45C24"
GOLD = "#F4CFAC"
CM = LinearSegmentedColormap.from_list("std", ["#366790", "#F7F7F5", "#BA6457"])
NORM = TwoSlopeNorm(0, -1.5, 2.5)
assert np.min([Z.min(), X.min()]) >= NORM.vmin and np.max([Z.max(), X.max()]) <= NORM.vmax
width_mm = 180


def page(h):
    global fig, a, H
    H = h
    fig = plt.figure(figsize=(width_mm / 25.4, h / 25.4))
    a = fig.add_axes([0, 0, 1, 1], xlim=(0, width_mm), ylim=(h, 0))
    a.axis("off")


def txt(x, y, s, fs=9, align="center", bold=False, color=INK):
    return a.text(
        x,
        y,
        s,
        fontsize=fs,
        ha=align,
        va="center",
        color=color,
        fontweight="bold" if bold else "normal",
        zorder=12,
    )


def ln(points, w=0.73, c=INK, ls="-", z=4):
    a.plot(*zip(*points), color=c, ls=ls, lw=w, zorder=z)


def arrow(*pts, w=0.85, sz=7.4, c=INK):
    if len(pts) > 2:
        ln(pts[:-1], w, c)
    a.add_patch(
        FancyArrowPatch(
            pts[-2],
            pts[-1],
            shrinkA=0,
            shrinkB=0,
            mutation_scale=sz,
            arrowstyle="-|>",
            color=c,
            lw=w,
            zorder=7,
        )
    )


def rect(x, y, w, h, fill, edge=INK, lw=0.68, z=1):
    a.add_patch(Rectangle((x, y), w, h, fc=fill, ec=edge, lw=lw, zorder=z))


def dot(x, y, r, fc=INK, ec=INK, lw=0.7, z=8):
    a.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z))


def poly(p, fc, ec=INK, lw=0.65, z=2):
    a.add_patch(Polygon(p, fc=fc, ec=ec, lw=lw, zorder=z))


def mat(x, y, w, h, values, edge=0.22):
    n, m = values.shape
    cells = []
    for i, j in np.ndindex(n, m):
        xx = x + j * w / m
        yy = y + i * h / n
        cells.append([(xx, yy), (xx + w / m, yy), (xx + w / m, yy + h / n), (xx, yy + h / n)])
    a.add_collection(
        PolyCollection(
            cells,
            facecolors=CM(NORM(values.ravel())),
            edgecolors="white",
            linewidths=edge,
            zorder=4,
        )
    )
    rect(x, y, w, h, "none", lw=0.65, z=5)


def bracket(x, y, w, label, fs=8.6):
    ln([(x, y), (x, y + 1.35), (x + w, y + 1.35), (x + w, y)])
    txt(x + w / 2, y + 4.5, label, fs)


def header(x, y, name):
    txt(x, y, name, 10, bold=True)


def grid(x, y, w):
    # Conceptual isometric cutaway. Wells show a shared reservoir, independent of any case.
    v = w / 10
    p = lambda i, j, k: (x + (i - j) * v, y + (i + j - 5) * v * 0.47 + k * v * 1.11)
    for k in range(3):
        for j in range(5):
            poly(
                [p(5, j, k), p(5, j + 1, k), p(5, j + 1, k + 1), p(5, j, k + 1)],
                ["#D5E3EF", "#C4D7E6", "#B7CFDF"][k],
                lw=0.46,
            )
        for i in range(5):
            poly(
                [p(i, 5, k), p(i + 1, 5, k), p(i + 1, 5, k + 1), p(i, 5, k + 1)],
                ["#E7EAE9", "#D5DEE3", "#C7D2D8"][k],
                lw=0.46,
            )
    for i in range(5):
        for j in range(5):
            poly(
                [p(i, j, 0), p(i + 1, j, 0), p(i + 1, j + 1, 0), p(i, j + 1, 0)], "#EDF3F7", lw=0.48
            )
    for i, j, col in [(1.5, 1.5, BLUE), (3.5, 1.5, RED), (1.5, 3.5, RED), (3.5, 3.5, RED)]:
        u, t = p(i, j, 0)
        ln([(u, t), (u, t - 1.6 * v)], 1.1)
        dot(u, t - 1.6 * v, 0.28 * v, col, INK, 0.55)
        dot(u, t, 0.13 * v, "white", INK, 0.5)


def tensor(x, y, w, h, shade):
    z = 1.55
    poly([(x, y), (x + z, y - z), (x + w + z, y - z), (x + w, y)], "white", lw=0.6)
    poly([(x + w, y), (x + w + z, y - z), (x + w + z, y + h - z), (x + w, y + h)], shade, lw=0.6)
    rect(x, y, w, h, shade, lw=0.6, z=3)
    for j in range(1, 5):
        ln([(x, y + j * h / 5), (x + w, y + j * h / 5)], 0.4, "#6C7480")


def tcn(x, y, w, h, branch, vertical=False):
    label = ["Pressure residual TCN", "Well-control TCN"][branch]
    tint = [BL, ROSE][branch]
    mid = ["#BCD5E9", "#E9C0BA"][branch]
    rect(x, y, w, h, tint, lw=0.82)
    txt(x + w / 2, y + 4.75, label, 9.5, bold=True)
    if vertical:
        locs = np.linspace(x + 8, x + w - 24.5, 4)
        cy = y + 12.8
    else:
        locs = np.linspace(x + 5.4, x + w - 18.4, 4)
        cy = y + 12.8
    ww = 6.0 if vertical else 4.6
    for idx, (u, d) in enumerate(zip(locs, dilations)):
        tensor(u - ww / 2, cy - 3.55, ww, 7.9, mid)
        txt(u + 0.5, y + h - 3.5, rf"$d={d}$", 8.45)
        if idx < 3:
            arrow((u + ww / 2 + 1.85, cy), (locs[idx + 1] - ww / 2 - 0.35, cy), w=0.68, sz=4.9)
    end = x + w - (10 if vertical else 7.1)
    arrow((locs[-1] + ww / 2 + 1.8, cy), (end - 5.8, cy), w=0.7, sz=5.1)
    rect(end - 5.6, cy - 4.4, 11.2, 8.8, "white", lw=0.66)
    txt(end, cy, "Linear", 7.9)
    txt(end, y + h - 3.5, ["Residual", "Sigmoid"][branch], 7.8)


def output(x, y, w, h):
    rect(x, y, w, h, CH, lw=0.82)
    txt(x + w / 2, y + 5, "BHP reconstruction", 9.3, bold=True)
    txt(x + w / 2, y + 10, "Residual + coarse BHP", 8.6)
    txt(x + w / 2, y + 14.6, "Minimum BHP limit", 8.6)


def mode(x, y, w, h):
    rect(x, y, w, h, STONE, lw=0.82)
    txt(x + w / 2, y + 5, "Well-control selection", 9.2, bold=True)
    txt(x + w / 2, y + 10.4, "ORAT or BHP control", 8.6)
    txt(x + w / 2, y + 15.3, "Other modes retained", 8.5)


def save(tag):
    file = figs / ("Fig01" if tag == "Fig1_A" else "Fig02")
    fig.savefig(file.with_suffix(".pdf"), metadata={"Title": tag})
    fig.savefig(file.with_suffix(".png"), dpi=600)
    plt.close(fig)
    with fitz.open(file.with_suffix(".pdf")) as f:
        p = f[0]
        assert not p.get_images() and len(p.get_drawings()) > 0
        print(
            tag,
            [
                (w[4], round(w[0], 1))
                for w in p.get_text("words")
                if not p.rect.contains(fitz.Rect(w[:4]))
            ],
        )
        for prefix, mm in [("proof", 180), ("print", 150)]:
            scale = (
                mm * 144 / (25.4 * p.rect.width)
                if prefix == "proof"
                else mm * 110 / (25.4 * p.rect.width)
            )
            p.get_pixmap(matrix=fitz.Matrix(scale, scale)).save(root / f"{prefix}{tag}.png")


def fig1a():
    page(77)
    for u, s in [
        (18, "Coarse-grid simulation"),
        (56, "WI feature fusion"),
        (102, "Independent TCNs"),
        (158, "Well-level prediction"),
    ]:
        header(u, 4.7, s)
    grid(18, 34, 27)
    txt(18, 57.4, "Multiwell schedules", 8.8)
    arrow((18, 54.5), (18, 49.45), sz=6.3)
    arrow((31.9, 34), (41, 34))
    mat(42, 23, 28.5, 12.6, X[:, :9].T, 0.1)
    mat(42, 35.6, 28.5, 9.8, X[:, 9:].T, 0.1)
    ln([(42, 35.6), (70.5, 35.6)], 0.95, z=6)
    txt(56.25, 19.1, "16 features per day", 8.75)
    txt(56.25, 49.3, "9 pooled features", 8.7)
    txt(56.25, 53.7, "+ 7 well features", 8.7)
    ln([(70.6, 34), (75, 34)])
    dot(75, 34, 0.66)
    for j, y in enumerate([16, 44.5]):
        arrow((75, 34), (75, y + 13.4), (79, y + 13.4))
        tcn(79, y, 47, 24.5, j)
    # Native coarse BHP bypasses both branches.
    arrow((27.45, 32.1), (27.45, 11.5), (158, 11.5), (158, 16))
    rect(76, 8.6, 39, 5.8, "white", "none", z=6)
    txt(95.5, 11.5, "Coarse-grid BHP", 9.2, bold=True)
    output(138, 16.35, 40, 18.4)
    mode(138, 42.7, 40, 19.8)
    arrow((126, 29.4), (131, 29.4), (131, 25.6), (137.7, 25.6))
    arrow((126, 57.9), (131, 57.9), (131, 52.5), (137.7, 52.5))
    arrow((158, 34.8), (158, 42.4))
    txt(102.5, 73.2, "Causal Conv1D + ReLU", 8.8)
    arrow((158, 62.7), (158, 67.4))
    txt(158, 71.4, "Predicted BHP and mode", 9.5, bold=True)
    save("Fig1_A")


def strip(x, y, w, h, data):
    mat(x, y, w, h, data[None, :], 0.42)


def pooled(x, y, w, h):
    strip(x, y, w, h, X[-1])
    ln([(x + w * 9 / 16, y), (x + w * 9 / 16, y + h)], 0.96, z=6)


def weighted_rows(x, y, w, h, gap, bar_x, bar_w):
    for j, weight in enumerate(W):
        yy = y + j * gap
        strip(x, yy, w, h, Z[j])
        rect(bar_x, yy + h * 0.23, bar_w, h * 0.54, "white", lw=0.55)
        rect(bar_x, yy + h * 0.23, bar_w * weight, h * 0.54, "#9AB9D3", lw=0.55, z=2)
        txt((bar_x + x + w) / 2, yy + h / 2, "×", 10.3)


def fig2b():
    page(87)
    txt(3, 4.7, "(a)   WI-weighted feature fusion", 10, "left", True)
    txt(97, 4.7, "(b)   Causal receptive field", 10, "left", True)
    # Three completion rows illustrate arbitrary active completion pooling.
    txt(23, 12.8, "Completion features", 8.95, bold=True)
    txt(59, 12.8, "Normalized WI weights", 8.95, bold=True)
    weighted_rows(3.8, 17.5, 39.6, 5.3, 9.2, 50, 18.2)
    for j in range(3):
        y = 20.15 + 9.2 * j
        ln([(70, y), (74, y), (77, 29.35)], 0.72)
    dot(79.2, 29.35, 3.25, BL)
    txt(79.2, 29.35, "Σ", 11.5)
    arrow((79.2, 32.75), (79.2, 43.4), (24, 43.4), (24, 49.8))
    strip(3.8, 50.1, 39.6, 5.3, X[-1, :9])
    strip(52.3, 50.1, 30.8, 5.3, U)
    txt(23.6, 59.6, "9 pooled features", 8.8)
    txt(67.7, 59.6, "7 well features", 8.8)
    arrow((23.6, 62.2), (23.6, 67.1))
    arrow((67.7, 62.2), (67.7, 67.1))
    pooled(3.8, 67.5, 79.3, 6.5)
    txt(43.5, 80.1, "16 features per day", 9.55, bold=True)
    # These are exact input-day spans, not neural weights, activations or output values.
    dx = 1.71
    right = 177
    left = right - 31 * dx
    txt(137, 12.8, "Input days per layer (kernel size 3)", 8.9, bold=True)
    for i, length in enumerate(receptive):
        y = 21 + 11.5 * i
        if i:
            txt(96, y, rf"Conv {i}   $d={dilations[i - 1]}$", 8.35, "left")
        else:
            txt(96, y, "Input", 8.35, "left")
        xx = right - length * dx
        rect(xx, y - 2.7, length * dx, 5.4, BL if i < 4 else "#D6E5F1", lw=0.73)
        if i:
            for j in range(1, length):
                ln([(xx + j * dx, y - 2.7), (xx + j * dx, y + 2.7)], 0.38, "#72889A")
            txt(xx - 2.0, y, str(length), 8.9, "right", True)
        else:
            txt(xx - 2.0, y, "1", 8.9, "right", True)
        if i < 4:
            ln([(xx, y + 2.8), (xx, y + 8.75)], 0.47, "#656565", "--")
    for v in [30, 20, 10, 0]:
        txt(right - (v + 0.5) * dx, 73.8, rf"$t-{v}$" if v else r"$t$", 8.5)
    bracket(left, 77, 31 * dx, "31-day receptive field", 9.25)
    save("Fig2_B")


if __name__ == "__main__":
    fig1a()
    fig2b()
