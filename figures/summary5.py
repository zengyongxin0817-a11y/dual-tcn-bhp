"""Aggregate fixed A-E results and verify the archived paired intervals."""

from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1] / "work/figures/chapter03_5"
metrics = ["orat_mae", "main_miss_pct", "main_false_pct", "main_mismatch_pct"]


def tcn(n):
    return (3 * n + 1) * 16 + 3 * (3 * 16 + 1) * 16 + 17


count = dict(A=0, B=17 * 29 + 3 * 30 * 29 + 30, C=tcn(7), D=tcn(16), E=2 * tcn(16))
assert list(count.values()) == [0, 3133, 2721, 3153, 6306]


def summarize():
    a = pd.read_csv(root / "cases.csv", float_precision="round_trip")
    assert not a.duplicated(["reservoir", "case", "method", "seed"]).any()
    seeds = a.groupby(["reservoir", "method", "seed"])[metrics].mean()
    mean = seeds.groupby(level=[0, 1]).mean()
    mean.insert(0, "parameters", [count[m] for _, m in mean.index])
    assert len(seeds) == 26
    return a, seeds, mean


if __name__ == "__main__":
    a, seeds, mean = summarize()
    pairs = pd.read_csv(root / "paired.csv", float_precision="round_trip")
    for res, n, rng in [("SPE9", 64, 20261204), ("Norne", 32, 20261205)]:
        sub = a[a.reservoir == res]
        assert len(sub) == 13 * n and sub.groupby("case").size().eq(13).all()
        x = sub.groupby(["method", "case"])[metrics].mean()
        draws = np.random.default_rng(rng).integers(n, size=(20000, n))
        for p in pairs[pairs.reservoir == res].itertuples():
            l, r = p.pair.split("-")
            v = (x.loc[l, p.metric] - x.loc[r, p.metric]).values
            lo, hi = np.quantile(v[draws].mean(1), [0.025, 0.975])
            np.testing.assert_allclose(
                [v.mean(), lo, hi], [p.gain, p.lower, p.upper], atol=1e-11, rtol=0
            )
            assert ((v > 0).sum(), (v < 0).sum(), (v == 0).sum()) == (p.improved, p.worse, p.tied)
    mean.to_csv(root / "table4.csv")
    seeds.to_csv(root / "seeds.csv")
    print(mean.round(5).to_string())
    print(
        seeds.groupby(level=[0, 1])[["orat_mae", "main_miss_pct", "main_mismatch_pct"]]
        .agg(["min", "max"])
        .round(3)
        .to_string()
    )
