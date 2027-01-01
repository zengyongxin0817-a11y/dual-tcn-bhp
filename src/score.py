import numpy as np
import pandas as pd
import tomli as tomllib
from registry import budgets, checkplan, days, folder, ids, read, reservoirs, seeds, splits


def truth(case, grid):
    r = splits.loc[case, "reservoir"]
    d = checkplan(case, grid)
    cols = ["bhp_psia", "active_control"] if r == "SPE9" else ["bhp_bara", "actual_control"]
    return tuple(d[k].to_numpy().reshape(-1, days[r]) for k in cols)


def simulation(case):
    r = splits.loc[case, "reservoir"]
    out = {}
    for g in ["coarse", "fine"]:
        d = folder(case, g)
        if r == "SPE9":
            t = read(d / "timing.csv").iloc[0].to_dict()
        else:
            info = tomllib.loads((d / "summary.toml").read_text())
            t = dict(
                setup_s=info["setup_wall_seconds"],
                solve_s=info["solve_wall_seconds"],
                wall_s=float((d / "wall.txt").read_text()),
                **read(d / "extra.csv").iloc[0].to_dict(),
            )
        for k in ["setup_s", "solve_s", "wall_s", "export_s", "extract_s"]:
            out[g + "_" + k] = t[k]
    return out


def paired(df):
    results = []
    fields = [
        "orat_mae",
        "orat_rmse",
        "orat_p95",
        "full_mae",
        "main_miss_pct",
        "main_false_pct",
        "main_mismatch_pct",
        "conflict_pct",
        "pressure_mismatch_pct",
        "lrat_mae",
    ]
    for r, seed in zip(reservoirs, [20261204, 20261205]):
        names = ids(r, "test")
        n = len(names)
        idx = np.random.default_rng(seed).integers(0, n, (20000, n))
        weights = np.zeros((20000, n))
        np.add.at(weights, (np.arange(20000)[:, None], idx), 1)
        bs = list(budgets[budgets.reservoir == r].budget)
        pairs = [(0, bs[-1]), (8, bs[-1])] + list(zip(bs, bs[1:]))
        for well, part in df[df.reservoir == r].groupby("well"):
            for s in [0] + seeds:
                sub = part if s == 0 else part[part.seed.isin([0, s])]
                table = sub.groupby(["budget", "case"])[fields].mean()
                for a, b in pairs:
                    diff = table.loc[a].loc[names] - table.loc[b].loc[names]
                    for metric in fields if well == "ALL" else ["orat_mae"]:
                        vector = diff[metric].to_numpy()
                        good = np.isfinite(vector)
                        low = high = avg = np.nan
                        valid = 0
                        if good.any():
                            den = weights @ good.astype(float)
                            keep = den > 0
                            vals = (weights @ np.nan_to_num(vector))[keep] / den[keep]
                            low, high = np.percentile(vals, [2.5, 97.5])
                            avg = vector[good].mean()
                            valid = len(vals)
                        results.append(
                            dict(
                                reservoir=r,
                                well=well,
                                seed=s or "mean",
                                base=a,
                                comparison=b,
                                metric=metric,
                                gain=avg,
                                lower=low,
                                upper=high,
                                valid_cases=good.sum(),
                                draws=valid,
                                improved=(vector > 0).sum(),
                                worse=(vector < 0).sum(),
                                tied=(vector == 0).sum(),
                                regressed=" ".join(np.array(names)[vector < 0]),
                            )
                        )
    return pd.DataFrame(results)
