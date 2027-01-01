"""Derive compact, lossless plotting inputs from audited score arrays.
Pressure scatter is binned at full sample count; no holdout point is subsampled.
The archived predictions are never averaged before scoring. No model calls."""

from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parents[1] / "work/figures/chapter03_2"
d = np.load(out / "raw.npz")
store = {}
for res, interval in [("SPE9", (940, 3700)), ("Norne", (56, 230))]:
    w, c, v, p, m = [d[res + s] for s in ("w", "c", "well", "p", "mode")]
    g = v[:, :, 0] - v[:, :, 1:].mean(-1)
    assert np.isfinite(g).all()
    order = np.argsort(g, axis=None, kind="stable")
    for k, label in [(order[(g.size - 1) // 2], "typ"), (order[0], "min")]:
        i, j = np.unravel_index(k, g.shape)
        store[res + label + "name"] = c[i] + " / " + w[j]
        store[res + label + "p"] = p[i, :, j]
        store[res + label + "m"] = m[i, :, j]
        store[res + label + "v"] = v[i, j]
    for s in ["well", "all", "ci", "w", "c"]:
        store[res + s] = d[res + s]
    mask = m[:, 0] == 1
    edges = np.linspace(*interval, 181)
    store[res + "edges"] = edges
    for key, group in [("raw", [1]), ("fixed", [2, 3, 4])]:
        count = sum(
            np.histogram2d(p[:, 0][mask], p[:, k][mask], bins=(edges, edges))[0].astype("int32")
            for k in group
        )
        assert count.sum() == len(group) * mask.sum()
        print(res, key, count.sum(), count.max() / count.sum() * 100)
        store[res + key] = count
    store[res + "n"] = mask.sum()
    store[res + "orats"] = mask.sum(2)
    # Check the frozen LRAT fallback and its contribution to absolute errors.
    if res == "Norne":
        l = mask & (m[:, 1] == 3)
        assert np.all(p[:, 2:].transpose(0, 2, 3, 1)[l] == p[:, 1][l, None])
        e = abs(p[:, 2:] - p[:, 0, None])
        print(
            "E-2H",
            l.sum(),
            mask[:, :, :].sum((0, 2)),
            np.sum(e[:, :, 3] * l[:, None, 3]) / np.sum(e[:, :, 3] * mask[:, None, 3]),
        )
        print(
            "Mean contribution to case MAE",
            np.mean((e * l[:, None]).sum((2, 3)) / mask.sum((1, 2))[:, None]),
        )
        store["NorneLRAT"] = np.c_[
            l.sum((1, 2)), (e * l[:, None]).sum((2, 3)).mean(1) / mask.sum((1, 2))
        ]
np.savez_compressed(out / "inputs.npz", **store)
