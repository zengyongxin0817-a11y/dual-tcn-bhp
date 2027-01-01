"""Recompute the article numbers from the supplied compact data, without re-fitting."""

from pathlib import Path
import numpy as np, csv

root = Path(__file__).resolve().parents[1] / "work/figures/chapter03_2"
d = np.load(root / "inputs.npz")
rows = []
wells = []
cases = []
for r, rng in [("SPE9", 20261204), ("Norne", 20261205)]:
    a = d[r + "all"]
    b = d[r + "well"]
    cs = d[r + "c"]
    n = len(cs)
    coarse = a[:, 0]
    tcn = a[:, 1:].mean(1)
    gain = coarse - tcn
    ix = np.random.default_rng(rng).integers(0, n, (20000, n))
    ci = np.percentile(gain[ix].mean(1), [2.5, 97.5], axis=0)
    np.testing.assert_allclose(ci, d[r + "ci"], atol=1e-9, rtol=0)
    assert (a[:, 0:1, 0] > a[:, 1:, 0]).all()
    for j, m in enumerate(["MAE", "RMSE", "P95"]):
        mean0 = coarse[:, j].mean()
        mean1 = tcn[:, j].mean()
        rows.append([r, m, mean0, mean1, 100 * (1 - mean1 / mean0), gain[:, j].mean(), *ci[:, j]])
    for j, well in enumerate(d[r + "w"]):
        ma = b[:, j, 0]
        mb = b[:, j, 1:].mean(1)
        wells.append(
            [r, well, ma.mean(), mb.mean(), (ma < mb).sum(), n, d[r + "orats"][:, j].sum()]
        )
    for j, c in enumerate(cs):
        cases.append([r, c, d[r + "orats"][j].sum(), *a[j, :, 0], tcn[j, 0], gain[j, 0]])
    print(r, "gain range", gain[:, 0].min(), gain[:, 0].max(), "avg lower, upper", ci[:, 0])
    print("well-case losses", (b[:, :, 0] < b[:, :, 1:].mean(2)).sum())
    print("N and selections", int(d[r + "n"]), d[r + "typname"], d[r + "minname"])
    if r == "Norne":
        q = d["NorneLRAT"]
        print(
            "ORAT reference, LRAT coarse",
            q[:, 0].sum(),
            "of",
            int(d[r + "n"]),
            "MAE part (bar)",
            q[:, 1].mean(),
            "share (%)",
            100 * q[:, 1].mean() / tcn[:, 0].mean(),
        )
        print("T04 E-2H coarse LRAT days", np.sum(d[r + "minm"][1] == 3))
for fn, fields, vals in [
    ("table2.csv", "reservoir,metric,coarse,dual_tcn,reduction_pct,paired_gain,CI025,CI975", rows),
    (
        "well_mae.csv",
        "reservoir,well,coarse,dual_tcn,worse_schedules,total_schedules,orat_days",
        wells,
    ),
    (
        "schedule_mae.csv",
        "reservoir,schedule,orat_days,coarse,seed17,seed29,seed43,dual_tcn,paired_gain",
        cases,
    ),
]:
    with (root / fn).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(fields.split(","))
        w.writerows(vals)
