"""Table 5 and Fig.14. All source time fields in seconds. No new timing runs."""

from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1] / "work/figures/chapter03_6"


def read(name):
    return pd.read_csv(root / name, float_precision="round_trip")


def summarize():
    t = read("timings.csv")
    f = read("fit.csv")
    sim = read("training_simulation.csv")
    assert len(t) == 288 and not t.duplicated(["case", "seed"]).any()
    assert t.groupby("case").seed.apply(lambda x: sorted(x) == [17, 29, 43]).all()
    fixed = [c for c in t if c not in ["inference_s", "online_s", "seed"]]
    assert t[fixed].drop_duplicates().shape[0] == 96
    df = t.groupby(["reservoir", "case", "cold"], as_index=False)[
        [c for c in t if c.endswith("_s")]
    ].mean()
    df["coarse_other_s"] = df.coarse_wall_s - df.coarse_solve_s
    df["input_s"] = df.feature_s + df.normalization_s
    df["gain"] = df.fine_wall_s / df.online_s
    components = ["coarse_solve_s", "coarse_other_s", "input_s", "inference_s"]
    assert (df[components] > 0).all().all()
    np.testing.assert_allclose(df.online_s, df[components].sum(1), rtol=0, atol=1e-10)
    rows = []
    parts = []
    for r, b, n in [("SPE9", 128, 61), ("Norne", 64, 31)]:
        allcases = df[df.reservoir == r]
        a = allcases[~allcases.cold]
        assert len(a) == n and len(allcases) == b // 2
        avg = a.mean(numeric_only=True)
        tr = f[(f.reservoir == r) & (f.budget == b)]
        assert (
            len(tr) == 6 and tr.prep_s.nunique() == 1 and tr.groupby("seed").head(2).shape[0] == 6
        )
        train = tr.groupby("seed").fit_s.sum()
        data = sim[sim.reservoir == r]
        assert len(data) == b * 2 and not data.duplicated(["case", "grid"]).any()
        assert data.reuse.sum() == 16 and data.case.nunique() == b
        rows.append(
            dict(
                reservoir=r,
                train_n=b,
                nonfirst_n=n,
                test_n=len(allcases),
                fine_s=avg.fine_wall_s,
                coarse_s=avg.coarse_wall_s,
                online_s=avg.online_s,
                coarse_gain=avg.fine_wall_s / avg.coarse_wall_s,
                online_gain=avg.fine_wall_s / avg.online_s,
                median_ratio=a.gain.median(),
                all_ratio=allcases.fine_wall_s.mean() / allcases.online_s.mean(),
                online_extra_s=avg.online_s - avg.coarse_wall_s,
                coarse_pct=100 * avg.coarse_wall_s / avg.online_s,
                coarse_train_h=data[data.grid == "coarse"].wall_s.sum() / 3600,
                fine_train_h=data[data.grid == "fine"].wall_s.sum() / 3600,
                paired_train_h=data.wall_s.sum() / 3600,
                new_pairs_h=data[~data.reuse].wall_s.sum() / 3600,
                fit_pair_s=train.mean(),
                fit_3seeds_s=train.sum(),
                new_all_budgets_fit_s=f[(f.reservoir == r) & ~f.reused].fit_s.sum(),
            )
        )
        for field in components:
            parts.append([r, field, avg[field], 100 * avg[field] / avg.online_s])
    table = pd.DataFrame(rows).set_index("reservoir")
    print("Online ratios for this run", table.online_gain.round(2).tolist())
    return (
        df,
        table,
        pd.DataFrame(parts, columns=["reservoir", "stage", "mean_s", "percent_online"]),
    )


if __name__ == "__main__":
    d, t, c = summarize()
    print(t.T.round(6))
    print(c.round(6))
    d.to_csv(root / "case_times.csv", index=False)
    t.to_csv(root / "table5.csv")
    c.to_csv(root / "components.csv", index=False)
