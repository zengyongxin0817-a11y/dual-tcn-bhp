from pathlib import Path
import numpy as np, pandas as pd

here = Path(__file__).resolve().parents[1] / "work/figures/chapter03_3"
r = here.parents[1]
plans = r / "plans"
read = lambda f, **kw: pd.read_csv(f, float_precision="round_trip", **kw)
spl = read(plans / "splits.csv")
keys = [
    "main_miss",
    "main_false",
    "main_mismatch",
    "conflict",
    "main_miss_pct",
    "main_false_pct",
    "main_mismatch_pct",
    "conflict_pct",
]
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
    probs = []
    for t in s.itertuples():
        v = []
        c = t.case
        labels = []
        pr = []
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
                names = np.asarray(a["mode"])
                lab = np.where(names == "orat", 1, np.where(names == "bhp", 2, 3)).astype(np.uint8)
                active = labels[1] != 3
                floor = 1000.0 if res == "SPE9" else 60.0
                assert np.isin(names, ["orat", "bhp", "lrat"]).all()
                assert np.all((a["prob"][active] >= 0) & (a["prob"][active] <= 1))
                assert np.isnan(a["prob"][~active]).all()
                np.testing.assert_array_equal(
                    lab, np.where(active, np.where(a["prob"] >= 0.5, 2, 1), labels[1])
                )
                np.testing.assert_array_equal(
                    v[-1],
                    np.where(active, np.where(lab == 2, floor, np.maximum(floor, a["raw"])), v[1]),
                )
                labels.append(lab)
                pr.append(a["prob"])
        block.append(np.stack(v))
        modes.append(np.stack(labels))
        probs.append(np.stack(pr))
    values = np.stack(block)
    modes = np.stack(modes)
    prob = np.stack(probs)
    assert np.isfinite(values).all() and values.shape == (n, 5, len(ws), T)
    ref = scores[(scores.reservoir == res) & scores.budget.isin([0, bud])].set_index(
        ["case", "well", "seed"]
    )
    # Each entry is for one case and one realization. 0 identifies the deterministic solver.
    F = modes[:, 0]
    M = modes[:, 1:]
    P = values[:, 1:]
    tol = 1.0 if res == "SPE9" else 0.06894757293168361
    auxiliary = np.where(M == 3, 3, np.where(P > floor + tol, 1, 2))
    conflict = auxiliary != M
    assert np.all(M[:, 1:][conflict[:, 1:]] == 1)
    assert np.all(auxiliary[:, 1:][conflict[:, 1:]] == 2)
    for i, c in enumerate(cases):
        for j, w in enumerate(["ALL"] + ws):
            pick = slice(None) if j == 0 else j - 1
            truth = F[i, pick].ravel()
            bhp = truth == 2
            for s, seed in enumerate([0, 17, 29, 43]):
                m = M[i, s, pick].ravel()
                miss = np.sum(bhp & (m != 2))
                false = np.sum((~bhp) & (m == 2))
                diff = (truth != m).sum()
                cl = conflict[i, s, pick].sum()
                rate = lambda x, y: 100 * x / y if y else np.nan
                lk.append(
                    [
                        c,
                        w,
                        seed,
                        miss,
                        false,
                        diff,
                        cl,
                        rate(miss, bhp.sum()),
                        rate(false, (~bhp).sum()),
                        rate(diff, len(m)),
                        rate(cl, len(m)),
                    ]
                )
    table = pd.DataFrame(lk, columns=["case", "well", "seed"] + keys).set_index(
        ["case", "well", "seed"]
    )
    original = ref.loc[table.index, keys]
    np.testing.assert_allclose(table.values, original.values, rtol=0, atol=2e-12, equal_nan=True)
    print(
        res,
        "locked comparisons",
        len(table),
        "max deviation",
        np.nanmax(abs(table.values - original.values)),
    )
    mat = np.empty((n, 4, 3, 3), int)
    for i in range(n):
        for j in range(4):
            mat[i, j] = np.bincount(
                (3 * (F[i].ravel() - 1) + M[i, j].ravel() - 1), minlength=9
            ).reshape(3, 3)
    assert np.all(mat.sum((2, 3)) == T * len(ws))
    # Selection depends exclusively on the fine-grid labels, with schedule and well ID as tie breakers.
    ii, jj = np.where((F == 1).any(-1) & (F == 2).any(-1))
    rank = np.argsort((F[ii, jj] == 2).sum(-1), kind="stable")
    h = rank[(len(rank) - 1) // 2]
    i = ii[h]
    j = jj[h]
    print(
        "selected",
        cases[i],
        ws[j],
        len(rank),
        (len(rank) + 1) // 2,
        "BHP days",
        (F[i, j] == 2).sum(),
    )
    for row in modes[i, :, j]:
        print("switches", np.where(row[1:] != row[:-1])[0] + 2)
    # Save compact, lossless mode and conflict arrays. Retain only the selected pressure and probability traces.
    for key, val in dict(
        cases=np.array(cases),
        wells=np.array(ws),
        modes=modes,
        conflict=conflict,
        ij=np.array([i, j]),
        p=values[i, :, j],
        prob=prob[i, :, j],
        mat=mat,
    ).items():
        store[res + key] = val
    a = table.reset_index().query('well=="ALL"')[keys[4:]].values.reshape(n, 4, 4)
    diff = a[:, 0] - a[:, 1:].mean(1)
    ix = np.random.default_rng(rng).integers(0, n, (20000, n))
    lo, hi = np.percentile(diff[ix].mean(1), [2.5, 97.5], axis=0)
    z = (
        pairs[
            (pairs.reservoir == res)
            & (pairs.well == "ALL")
            & (pairs.seed == "mean")
            & (pairs.base == 0)
            & (pairs.comparison == bud)
        ]
        .set_index("metric")
        .loc[keys[4:]]
    )
    np.testing.assert_allclose(
        np.stack([diff.mean(0), lo, hi]), z[["gain", "lower", "upper"]].values.T, rtol=0, atol=1e-10
    )
    print("mean rates (coarse, 3 seeds, model mean)", np.vstack([a.mean(0), a[:, 1:].mean((0, 1))]))
    print("pooled counts", mat[:, 0].sum(0), mat[:, 1:].sum((0, 1)))
    print(
        "conflicts by variant",
        conflict.sum((0, 2, 3)),
        "mode errors by variant",
        (F[:, None] != M).sum((0, 2, 3)),
    )
    print("improve,worse,tie", (diff > 0).sum(0), (diff < 0).sum(0), (diff == 0).sum(0))
np.savez_compressed(here / "inputs.npz", **store)
