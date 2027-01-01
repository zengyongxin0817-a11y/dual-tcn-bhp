"""Retrospective low-BHP-control screening from frozen target-well counts.
The pilot groups and the independent test sets are never mixed. Lower is better.
"""

from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr

root = Path(__file__).resolve().parents[1] / "work/figures/chapter03_7"


def lowest(count, k):
    levels = np.sort(np.asarray(count))
    # Never arbitrarily split ties. Neither reference nor predictions have a straddling tie.
    if not levels[k - 1] < levels[k]:
        raise ValueError("Selection cutoff falls inside a tied group")
    return count <= levels[k - 1]


def analyse():
    d = pd.read_csv(root / "mode_counts.csv")
    assert len(d) == 384 and not d.duplicated(["reservoir", "case", "seed"]).any()
    assert np.all(d.n == d.n_orat + d.n_bhp + d.n_lrat)
    assert np.all(d.main_pred_bhp - d.n_bhp == d.main_false - d.main_miss)
    rows = []
    detail = []
    for res, n, prefix, days in [("SPE9", 64, "Y", 22500), ("Norne", 32, "T", 720)]:
        t = d[d.reservoir == res]
        k = n // 4
        assert t.n.eq(days).all() and len(t) == 4 * n
        cases = [f"{prefix}{i:02d}" for i in range(1, n + 1)]
        ref = t[t.seed == 0].set_index("case").loc[cases, "n_bhp"]
        truth = lowest(ref, k)
        rank = ref.rank(method="average")
        for seed in [0, 17, 29, 43]:
            s = t[t.seed == seed].set_index("case").loc[cases].copy()
            assert s.n_bhp.equals(ref)
            model = "Coarse" if seed == 0 else "TCN " + str(seed)
            pred = s.main_pred_bhp
            pick = lowest(pred, k)
            assert truth.sum() == pick.sum() == k
            pr = pred.rank(method="average")
            rho = rank.corr(pr)
            np.testing.assert_allclose(rho, spearmanr(ref, pred)[0], atol=1.0e-13, rtol=0)
            hits = int((truth & pick).sum())
            rp = ref * 100 / days
            pp = pred * 100 / days
            s = s.assign(
                method=model,
                ref_pct=rp,
                pred_pct=pp,
                error_pp=pp - rp,
                ref_rank=rank,
                pred_rank=pr,
                reference=truth,
                selected=pick,
                hit=truth & pick,
                missed=truth & ~pick,
                extra=~truth & pick,
            )
            if seed == 0:
                baseline = s.copy()
            s["risk_error_larger"] = s.error_pp.abs() > baseline.error_pp.abs()
            s["rank_error_larger"] = (pr - rank).abs() > (baseline.pred_rank - rank).abs()
            detail.append(s.reset_index())
            ids = lambda mask: " ".join(s.loc[mask].sort_values("ref_rank", kind="stable").index)
            rows.append(
                dict(
                    reservoir=res,
                    method=model,
                    n=n,
                    k=k,
                    ref_cutoff_days=ref[truth].max(),
                    pred_cutoff_days=pred[pick].max(),
                    ref_next_days=ref[~truth].min(),
                    pred_next_days=pred[~pick].min(),
                    rho=rho,
                    hits=hits,
                    hit_pct=100 * hits / k,
                    missed=ids(truth & ~pick),
                    extra=ids(~truth & pick),
                    lost_coarse_hits=ids(baseline.hit & ~pick),
                    risk_mae_pp=s.error_pp.abs().mean(),
                    risk_error_larger=int(s.risk_error_larger.sum()),
                    rank_error_larger=int(s.rank_error_larger.sum()),
                )
            )
    return pd.concat(detail, ignore_index=True), pd.DataFrame(rows)


if __name__ == "__main__":
    a, b = analyse()
    a.to_csv(root / "schedule_risk.csv", index=False)
    b.to_csv(root / "screening.csv", index=False)
    print(b.round(5).to_string(index=False))
