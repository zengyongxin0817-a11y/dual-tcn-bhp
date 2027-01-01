"""Read-only extraction from the final 64/32 experiment; uses work/ for all inputs."""

from pathlib import Path
import hashlib, re
import numpy as np, pandas as pd

base = Path(__file__).resolve().parents[1] / "work"
out = base / "figures/chapter03_1"
out.mkdir(parents=True, exist_ok=True)
sp = base / "spe9"
no = base / "norne"
src = base / "inputs/geoenergyio"
plans = base / "plans"
read = lambda p: pd.read_csv(p, float_precision="round_trip")
spl = read(plans / "splits.csv")
S = ["PRODU" + str(i) for i in range(2, 27)]
N = ["B-2H", "B-3H", "D-2H", "E-2H"]
data = {}
for res, ws, bud, rate, L, prefix in [
    ("SPE9", S, 128, "target_stb_d", 900, "Y"),
    ("Norne", N, 64, "orat_sm3_day", 180, "T"),
]:
    p = plans / (res + "_schedules.csv")
    tab = read(p)
    a = spl[spl.reservoir == res]
    cases = lambda s: a[a.split == s].sort_values("rank").case.tolist()
    assert [len(cases(s)) for s in ("train", "validation", "test")] == [bud, 8, bud // 2]

    assert cases("test") == [prefix + f"{i:02d}" for i in range(1, bud // 2 + 1)]
    mat = tab.pivot(index="case", columns=["well", "stage"], values=rate).sort_index(axis=1)
    assert set(mat.index) == set(a.case) and a.rate_vector_sha256.is_unique
    for row in a.itertuples():
        assert (
            hashlib.sha256(",".join(f"{v:.6f}" for v in mat.loc[row.case]).encode()).hexdigest()
            == row.rate_vector_sha256
        )
    if res == "SPE9":
        for group, n in [("train", 8), ("test", 4)]:
            assert np.all(
                np.sort(mat.loc[cases(group)].to_numpy(), axis=0)
                == np.repeat(np.rint(np.linspace(100, 1500, 16)), n)[:, None]
            )
        for i, w in enumerate(ws):
            assert (
                tab[tab.well == w].sort_values(["case", "stage"]).last_day.to_numpy().reshape(-1, 5)
                == np.r_[np.array([150, 300, 540, 720]) + 10 * (i % 5), 900]
            ).all()
    else:
        bd = read(base.parent / "design/input/bounds.csv").set_index("well").loc[ws]
        for w in ws:
            x = tab[tab.well == w]
            lo, hi = bd.loc[w, ["target_lower_sm3_day", "target_upper_sm3_day"]]
            assert x.range_quantile.between(0.25, 0.75).all()
            np.testing.assert_allclose(
                lo + (hi - lo) * x.range_quantile, x[rate], atol=5.01e-7, rtol=0
            )
            print(w, "middle half", lo + (hi - lo) * 0.25, lo + (hi - lo) * 0.75)
        assert (
            (tab.bhp_floor_bara == 60).all()
            and (tab.gas_limit_sm3_day == 4e6).all()
            and (tab.liquid_limit_sm3_day == 8000).all()
        )
    for c in cases("test")[:2]:
        z = tab[tab.case == c]
        A = np.full((len(ws), L), np.nan)
        for t in z.itertuples():
            A[ws.index(t.well), t.first_day - 1 : t.last_day] = getattr(t, rate)
        assert np.isfinite(A).all()
        data[c] = A
    print(res, len(a), "unique verified")


def kw(p, name):
    text = re.sub("--[^\n]*", "", p.read_text("latin1"))
    raw = re.search(r"^\s*" + name + r"\s+([^/]+)/", text, re.M)[1].split()
    return np.array(
        [
            float(t.split("*")[-1])
            for t in raw
            for _ in range(int(t.split("*")[0]) if "*" in t else 1)
        ]
    )


for res in ["SPE9", "Norne"]:
    if res == "SPE9":
        shape = (24, 25, 15)
        g = sp / "models/source/SPE9.GRDECL"
        a = read(sp / "audit/partition.csv")
        c = read(sp / "audit/fine_initial_cells.csv")
        w = read(sp / "audit/completions.csv")
        w = w[w.model == "coarse2"].copy()
        w["cell"] = w.fine_cell
        block = a.coarse2_cell.to_numpy()
        assert np.array_equal(block[w.cell - 1], w.assigned_cell)
        perm = kw(g.with_name("PERMVALUES.DATA"), "PERMX")
        assert len(perm) == 9000 and len(set(block)) == 2340
        scale = 0.3048
    else:
        shape = (46, 112, 22)
        g = src / "INCLUDE/GRID/IRAP_1005.GRDECL"
        a = c = read(no / "static/fine_cells.csv")
        w = read(no / "coarse/completion_mapping.csv")
        block = read(no / "coarse/partition.csv").coarse_cell.to_numpy()
        assert (
            len(c) == 44431
            and len(set(block)) == 20429
            and np.array_equal(block[w.cell - 1], w.coarse_cell)
        )
        assert (np.bincount(block)[block[w.cell - 1]] == 1).all()
        perm = c.perm_x_m2.to_numpy() / 9.869233e-16
        scale = 1.0
    nx, ny, nz = shape
    i, j, k = a[["i", "j", "k"]].to_numpy(int).T - 1
    if res == "SPE9":
        perm = perm[i + nx * (j + ny * k)]
    assert np.all(perm > 0)
    pillars = kw(g, "COORD").reshape(ny + 1, nx + 1, 2, 3)
    dep = kw(g, "ZCORN").reshape(2 * nz, 2 * ny, 2 * nx)
    v = []
    for side in [0, 1]:
        for u, h in [(0, 0), (1, 0), (1, 1), (0, 1)]:
            z = dep[2 * k + side, 2 * j + h, 2 * i + u]
            s, t = pillars[j + h, i + u].transpose(1, 0, 2)
            v.append(
                np.c_[s[:, :2] + ((z - s[:, 2]) / (t[:, 2] - s[:, 2]))[:, None] * (t - s)[:, :2], z]
            )
    v = np.stack(v, axis=1) * scale / 1000
    xyz = c[["x_m", "y_m", "z_m"]].to_numpy() / 1000
    assert np.max(np.linalg.norm(xyz - v.mean(1), axis=1)) < 0.1
    wells = (
        w.merge(c[["cell", "x_m", "y_m"]], on="cell").groupby("well")[["x_m", "y_m"]].mean() / 1000
    )
    assert len(wells) == (26 if res == "SPE9" else 36)
    print(
        res,
        len(perm),
        np.percentile(perm, [0, 1, 50, 99, 100]),
        v[0, :4],
        wells.loc[N] if res == "Norne" else "",
    )
    for key, val in dict(
        v=v,
        ijk=np.c_[i, j, k] + 1,
        block=block,
        perm=perm,
        wells=np.array(wells.index, dtype="U12"),
        xy=wells.to_numpy(),
    ).items():
        data[res + key] = val
np.savez_compressed(out / "inputs.npz", **data)
