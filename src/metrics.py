import numpy as np
from registry import floors, scale

tol = {k: v / 100 for k, v in scale.items()}


def rate(a, b):
    return a * 100 / b if b else np.nan


def pressure_stats(y, p, mask, prefix):
    err = (p - y)[mask]
    if not err.size:
        return {prefix + k: np.nan for k in ["mae", "rmse", "p95"]}
    return {
        prefix + "mae": abs(err).mean(),
        prefix + "rmse": np.sqrt(np.mean(err * err)),
        prefix + "p95": np.quantile(abs(err), 0.95, method="linear"),
    }


def control(ref, mode, prefix):
    bhp = ref == "bhp"
    orat = ref == "orat"
    other = ~(bhp | orat)
    lrat = ref == "lrat"
    pred = mode == "bhp"
    mismatch = mode != ref
    missed = bhp & ~pred
    false = ~bhp & pred
    counts = {
        "miss": missed.sum(),
        "false": false.sum(),
        "false_orat": (false & orat).sum(),
        "miss_orat": (missed & (mode == "orat")).sum(),
        "mismatch": mismatch.sum(),
        "other_mismatch": (other & mismatch).sum(),
        "lrat_mismatch": (lrat & mismatch).sum(),
        "pred_bhp": pred.sum(),
        "pred_orat": (mode == "orat").sum(),
        "pred_lrat": (mode == "lrat").sum(),
        "pred_other": (~np.isin(mode, ["orat", "bhp", "lrat"])).sum(),
        "orat_as_lrat": (orat & (mode == "lrat")).sum(),
        "bhp_as_lrat": (bhp & (mode == "lrat")).sum(),
        "lrat_as_orat": (lrat & (mode == "orat")).sum(),
        "lrat_as_bhp": (lrat & pred).sum(),
    }
    rates = {
        "miss_pct": rate(missed.sum(), bhp.sum()),
        "false_pct": rate(false.sum(), (~bhp).sum()),
        "false_orat_pct": rate((false & orat).sum(), orat.sum()),
        "miss_orat_pct": rate((missed & (mode == "orat")).sum(), bhp.sum()),
        "mismatch_pct": rate(mismatch.sum(), len(ref)),
        "lrat_mismatch_pct": rate((lrat & mismatch).sum(), lrat.sum()),
        "other_mismatch_pct": rate((other & mismatch).sum(), other.sum()),
    }
    return {prefix + k: v for k, v in {**counts, **rates}.items()}


def stats(res, ref, coarse, pred, method):
    y, truth = [v.ravel() for v in ref]
    raw, co = [v.ravel() for v in coarse]
    p, m = [v.ravel() for v in pred]
    assert len(y) == len(p) == len(m) == len(truth)
    orat = truth == "orat"
    bhp = truth == "bhp"
    lrat = truth == "lrat"
    third = ~np.isin(co, ["orat", "bhp"])
    threshold = np.where(
        np.isin(m, ["orat", "bhp"]), np.where(p > floors[res] + tol[res], "orat", "bhp"), m
    )
    out = dict(
        n=len(y),
        n_orat=orat.sum(),
        n_bhp=bhp.sum(),
        n_lrat=lrat.sum(),
        n_other=(~(orat | bhp | lrat)).sum(),
        n_coarse_third=third.sum(),
        n_coarse_lrat=(co == "lrat").sum(),
        n_coarse_third_fine_orat=(third & orat).sum(),
        n_coarse_third_fine_bhp=(third & bhp).sum(),
        n_coarse_third_fine_lrat=(third & lrat).sum(),
        n_coarse_third_fine_other=(third & ~(bhp | orat | lrat)).sum(),
    )
    for mask, tag in [
        (orat, "orat_"),
        (np.ones(len(y), bool), "full_"),
        (bhp, "bhp_"),
        (lrat, "lrat_"),
        (third, "coarse_third_"),
    ]:
        out.update(pressure_stats(y, p, mask, tag))
    out.update(control(truth, m, "main_"))
    out.update(control(truth, threshold, "pressure_"))
    conflict = threshold != m
    out.update(
        conflict=conflict.sum(),
        conflict_pct=rate(conflict.sum(), len(m)),
        conflict_true_orat=(conflict & orat).sum(),
        conflict_true_bhp=(conflict & bhp).sum(),
        conflict_true_third=(conflict & ~(orat | bhp)).sum(),
    )
    if method == "Method":
        assert np.array_equal(m[third], co[third]) and np.array_equal(p[third], raw[third])
        assert np.all((m[conflict] == "orat") & (threshold[conflict] == "bhp"))
        assert np.all(p[m == "bhp"] == floors[res])
    assert out["main_mismatch"] >= out["main_miss"] + out["main_false"]
    return out
