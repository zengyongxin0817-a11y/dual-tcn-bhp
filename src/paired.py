import numpy as np
import pandas as pd
from registry import ids, reservoirs, seeds

pairs = ["A-E", "B-D", "C-D", "D-E"]
metrics = [
    "orat_mae",
    "orat_rmse",
    "orat_p95",
    "main_miss_pct",
    "main_false_pct",
    "main_mismatch_pct",
]


def paired(df):
    results = []
    for r, rng in zip(reservoirs, [20261204, 20261205]):
        cases = ids(r, "test")
        n = len(cases)
        index = np.random.default_rng(rng).integers(0, n, (20000, n))
        for well, part in df.query('reservoir==@r and group=="test"').groupby("well"):
            for s in [0] + seeds:
                subset = part if s == 0 else part[part.seed.isin([0, s])]
                data = subset.groupby(["method", "case"])[metrics].mean()
                for pair in pairs:
                    m1, m2 = pair.split("-")
                    d = data.loc[m1].loc[cases] - data.loc[m2].loc[cases]
                    for metric in metrics:
                        values = d[metric].to_numpy()
                        ok = np.isfinite(values)
                        score = low = high = np.nan
                        draws = 0
                        if ok.any():
                            score = values[ok].mean()
                            samples = values[index]
                            denom = np.isfinite(samples).sum(axis=1)
                            boot = np.nansum(samples, axis=1)[denom > 0] / denom[denom > 0]
                            low, high = np.quantile(boot, [0.025, 0.975])
                            draws = len(boot)
                        results.append(
                            dict(
                                reservoir=r,
                                group="test",
                                well=well,
                                seed=s or "mean",
                                pair=pair,
                                metric=metric,
                                gain=score,
                                lower=low,
                                upper=high,
                                valid_cases=ok.sum(),
                                draws=draws,
                                improved=(values > 0).sum(),
                                worse=(values < 0).sum(),
                                tied=(values == 0).sum(),
                                regressed=" ".join(np.array(cases)[values < 0]),
                            )
                        )
    return pd.DataFrame(results)
