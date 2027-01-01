"""Reproduce Fig. 12 statistics from case-level MAE. No model execution."""

from pathlib import Path
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[1] / "work/figures/chapter03_4"


def summarize():
    a = pd.read_csv(root / "case_mae.csv", float_precision="round_trip")
    a["step"] = a.step.astype(str)
    rows = []
    for (r, sp), d in a.groupby(["reservoir", "split"]):
        N = 8 if sp == "validation" else (64 if r == "SPE9" else 32)
        raw = d.query("budget==0").set_index("case").sort_index()
        assert raw.index.is_unique and len(raw) == N and raw.n_orat.gt(0).all()
        for t in ["final", "600"] if sp == "validation" else ["final"]:
            first = last = None
            for b, g in d[d.step == t].groupby("budget"):
                tab = g.pivot(index="case", columns="seed", values="orat_mae").sort_index()
                assert tab.index.equals(raw.index) and list(tab.columns) == [17, 29, 43]
                assert (
                    np.isfinite(tab.values).all()
                    and (g.set_index("case").n_orat == raw.loc[g.case].n_orat).all()
                )
                assert g.updates.nunique() == 1
                seeds = tab.mean(0)
                per_case = tab.mean(1)
                mean = seeds.mean()
                assert np.isclose(mean, per_case.mean())
                rows.append(
                    [
                        r,
                        sp,
                        t,
                        b,
                        N,
                        int(g.updates.iloc[0]),
                        raw.orat_mae.mean(),
                        *seeds,
                        mean,
                        seeds.min(),
                        seeds.max(),
                        int((per_case > last).sum()) if last is not None else None,
                        int((per_case < first).sum()) if last is not None else None,
                    ]
                )
                if last is None:
                    first = per_case
                last = per_case
    result = pd.DataFrame(
        rows,
        columns="reservoir split step budget n_cases updates coarse seed17 seed29 seed43 mean low high worse_than_previous better_than_8".split(),
    )
    assert len(result) == 27
    return result


if __name__ == "__main__":
    q = summarize()
    q.to_csv(root / "learning_curve.csv", index=False)
    print(
        q[["reservoir", "split", "step", "budget", "mean", "worse_than_previous", "better_than_8"]]
        .round(5)
        .to_string(index=False)
    )
