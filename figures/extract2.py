from pathlib import Path
import numpy as np, pandas as pd

here = Path(__file__).resolve().parents[1] / "work/figures/chapter03_2"
r = here.parents[1]
plans = r / "plans"
read = lambda f, **kw: pd.read_csv(f, float_precision="round_trip", **kw)
spl = read(plans / "splits.csv")
keys = ["orat_mae", "orat_rmse", "orat_p95"]
scores = read(
    r / "scores.csv", usecols=["reservoir", "case", "well", "seed", "budget", "n_orat"] + keys
)
pairs = read(r / "paired.csv")
store = {}
for res, prefix, ws, T, bud, rng in [
    ("SPE9", "Y", ["PRODU" + str(j) for j in range(2, 27)], 900, 128, 20261204),
    ("Norne", "T", ["B-2H", "B-3H", "D-2H", "E-2H"], 180, 64, 20261205),
]:
    s = spl[(spl.reservoir == res) & (spl.split == "test")].sort_values("rank")
    n = len(s)
    cases = s.case.tolist()
    assert n == bud // 2 and cases == [prefix + f"{j:02d}" for j in range(1, n + 1)]
    report, pressure, control = (
        ("daily.csv", "bhp_psia", "active_control")
        if res == "SPE9"
        else ("report_ends.csv", "bhp_bara", "actual_control")
    )
    ix = pd.MultiIndex.from_product([ws, range(1, T + 1)])
    block = []
    modes = []
    lk = []
    for t in s.itertuples():
        v = []
        c = t.case
        labels = []
        for g in ["fine", "coarse"]:
            p = r / "runs" / res / c / g
            z = read(p / report, usecols=["well", "day", pressure, control])
            z = z[z.well.isin(ws) & np.isclose(z.day, z.day.round(), atol=1e-8, rtol=0)].copy()
            z.day = z.day.round().astype(int)
            assert len(z) == len(ix)
            z = z.set_index(["well", "day"], verify_integrity=True).loc[ix]
            assert z[control].isin(["orat", "bhp", "lrat"]).all()
            labels.append(
                z[control]
                .map({"orat": 1, "bhp": 2, "lrat": 3})
                .to_numpy(np.uint8)
                .reshape(len(ws), T)
            )
            v.append(z[pressure].to_numpy().reshape(len(ws), T))
        p = r / "predictions" / res / c
        for seed in (17, 29, 43):
            f = p / f"{bud}_{seed}.npz"
            with np.load(f) as a:
                v.append(a["p"])
        block.append(np.stack(v))
        modes.append(np.stack(labels))
    values = np.stack(block)
    modes = np.stack(modes)
    assert np.isfinite(values).all() and values.shape == (n, 5, len(ws), T)
    store[res + "p"] = values
    store[res + "mode"] = modes
    store[res + "w"] = np.array(ws)
    store[res + "c"] = np.array(cases)
    mask = modes[:, 0] == 1
    ref = scores[(scores.reservoir == res) & scores.budget.isin([0, bud])].set_index(
        ["case", "well", "seed"]
    )
    # Case-wise and well-wise score checks against the full locked CSV.
    for i, c in enumerate(cases):
        for j, w in enumerate(["ALL"] + ws):
            m = mask[i] if j == 0 else mask[i, j - 1]
            err = values[i, 1:] - values[i, 0]
            e = abs((err if j == 0 else err[:, j - 1])[:, m])
            vals = (
                np.c_[
                    e.mean(1),
                    np.sqrt((e**2).mean(1)),
                    np.quantile(e, 0.95, axis=1, method="linear"),
                ]
                if e.shape[1]
                else np.full((4, 3), np.nan)
            )
            for a, seed in enumerate([0, 17, 29, 43]):
                lk.append([c, w, seed, int(m.sum()), *vals[a]])
    a = pd.DataFrame(lk, columns=["case", "well", "seed", "n_orat"] + keys).set_index(
        ["case", "well", "seed"]
    )
    frozen = ref.loc[a.index, ["n_orat"] + keys]
    np.testing.assert_allclose(a.values, frozen.values, atol=1e-9, rtol=1e-12, equal_nan=True)
    print(
        res,
        "ORAT",
        mask.sum(),
        "all",
        mask.size,
        "max diff",
        np.nanmax(abs(a.values - frozen.values)),
        "records",
        len(a),
    )
    allv = a.reset_index().query('well=="ALL"')[keys].to_numpy().reshape(n, 4, 3)
    gains = allv[:, 0] - allv[:, 1:].mean(1)
    boot = np.random.default_rng(rng).integers(0, n, (20000, n))
    ci = np.percentile(gains[boot].mean(1), [2.5, 97.5], axis=0)
    rec = (
        pairs[
            (pairs.reservoir == res)
            & (pairs.well == "ALL")
            & (pairs.seed == "mean")
            & (pairs.base == 0)
            & (pairs.comparison == bud)
        ]
        .set_index("metric")
        .loc[keys]
    )
    np.testing.assert_allclose(
        np.vstack([gains.mean(0), ci]), rec[["gain", "lower", "upper"]].values.T, atol=1e-9, rtol=0
    )
    print("coarse, corrected, relative %, mean gain, CI, win cases")
    avg = allv.mean(0)
    print(
        np.vstack(
            [
                avg[0],
                avg[1:].mean(0),
                100 * gains.mean(0) / avg[0],
                gains.mean(0),
                ci,
                (gains > 0).sum(0),
            ]
        )
    )
    print("by seed", avg[1:], (allv[:, 0:1, 0] > allv[:, 1:, 0]).sum(0))
    print(
        "MAE range",
        np.array([allv[:, 0, 0], allv[:, 1:, 0].mean(1), gains[:, 0]]).min(1),
        np.array([allv[:, 0, 0], allv[:, 1:, 0].mean(1), gains[:, 0]]).max(1),
    )
    print("zero ORAT rows, negatives, ties")
    a = a.reset_index()
    a = a[a.well != "ALL"]
    v = a.orat_mae.to_numpy().reshape(n, len(ws), 4)
    g = v[:, :, 0] - v[:, :, 1:].mean(-1)
    print(np.isnan(g).sum(), (g < 0).sum(), (g == 0).sum())
    print("well stats")
    print(
        pd.DataFrame(
            np.c_[
                mask.sum(2).astype(bool).sum(0),
                np.nanmean(v[:, :, 0], 0),
                np.nanmean(v[:, :, 1:], (0, 2)),
                np.nanmean(g, 0),
                (g < 0).sum(0),
            ],
            index=ws,
        ).round(4)
    )
    for k in [np.nanargmin(abs(g - np.nanmedian(g))), np.nanargmin(g)]:
        i, j = np.unravel_index(k, g.shape)
        print(
            "selected",
            cases[i],
            ws[j],
            g[i, j],
            v[i, j, 0],
            v[i, j, 1:].mean(),
            mask[i, j].sum(),
            np.unique(modes[i, 1, j, mask[i, j]], return_counts=True),
        )
    print(
        "true ORAT, coarse LRAT",
        ((modes[:, 1] == 3) & mask).sum(),
        "min max",
        values.min(),
        values.max(),
    )
    store[res + "all"] = allv
    store[res + "well"] = v
    store[res + "ci"] = ci
np.savez_compressed(here / "raw.npz", **store)
