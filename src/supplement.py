import numpy as np
import pandas as pd
from registry import days, ids, meta, reservoirs, root, seeds, wells

import registry as reg
import metrics
from pipeline import verify_predictions
from score import truth
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, auc

S = seeds
R = reservoirs
out = root / "supplement"


def save(name, frame):
    frame.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig", float_format="%.17g")


cols = [
    "orat_mae",
    "orat_rmse",
    "orat_p95",
    "full_mae",
    "full_rmse",
    "full_p95",
    "bhp_mae",
    "main_miss_pct",
    "main_false_pct",
    "main_mismatch_pct",
    "conflict_pct",
    "pressure_mismatch_pct",
]
count_fields = [
    "n",
    "n_orat",
    "n_bhp",
    "n_lrat",
    "n_coarse_third",
    "main_miss",
    "main_false",
    "main_mismatch",
    "conflict",
    "conflict_true_orat",
    "conflict_true_bhp",
    "main_orat_as_lrat",
    "main_lrat_mismatch",
]
extra = [
    "reset_days",
    "reset_true_orat",
    "reset_true_bhp",
    "reset_abs_sum",
    "floor_violation",
    "bhp_above_floor",
    "orat_at_floor",
    "other_changed",
    "changed_modes",
]


def choose(r, data, method, seed):
    # Optimize whole-schedule mismatch. All schedules within a reservoir have the same size.
    # The classification change points are inclusive on the BHP side.
    default = 0.5 if method == "E" else reg.floors[r] + metrics.tol[r]
    vals = []
    pos = []
    fixed = 0
    for a in data:
        mask = a["eligible"]
        y = a["truth"]
        fixed += np.count_nonzero((a["mode"] != y) & ~mask)
        v = a["prob"][seed] if method == "E" else a["preds"][method, seed][0]
        vals.append(v[mask])
        pos.append(y[mask] == "bhp")
    values = np.concatenate(vals)
    true = np.concatenate(pos)
    if method == "E":
        # On the exact float64 scores, a threshold above the maximum gives all negatives.
        keys = np.unique(np.r_[0.0, values, 1.0, default])[::-1]
        val = -values
        cuts = -keys
    else:
        assert values.min() >= reg.floors[r] - 1e-7
        keys = np.unique(np.r_[reg.floors[r], values, default])
        keys = keys[keys >= reg.floors[r]]
        val = values
        cuts = keys
    order = np.argsort(val)
    s = np.r_[0, np.cumsum(np.where(true[order], -1, 1))]
    wrong = fixed + true.sum() + s[np.searchsorted(val[order], cuts, side="right")]
    best = np.flatnonzero(wrong == wrong.min())
    pick = best[np.argmin(abs(keys[best] - default))]
    limit = float(keys[pick])
    total = sum(a["truth"].size for a in data)
    return dict(
        reservoir=r,
        method=method,
        seed=seed,
        cutoff=limit,
        default=default,
        margin=limit - reg.floors[r] if method != "E" else np.nan,
        unit="probability" if method == "E" else ("psia" if r == "SPE9" else "bara"),
        candidates=len(keys),
        tied_candidates=len(best),
        n_cases=len(data),
        validation_default_pct=100 * wrong[keys == default][0] / total,
        validation_locked_pct=100 * wrong[pick] / total,
    )


def selected(r, a, method, seed, cut):
    mask = a["eligible"]
    if method == "E":
        below = a["prob"][seed] >= cut
        p = np.where(mask & below, reg.floors[r], a["preds"]["D", seed][0])
    else:
        p = a["preds"][method, seed][0]
        below = p <= cut
    m = np.where(mask, np.where(below, "bhp", "orat"), a["mode"])
    return p, m


def probstats(r, group, data, baseline, out, bins):
    for scope in ["all"] + (["B-2H"] if r == "Norne" else []):
        keep = np.ones(baseline.shape, bool)
        if scope == "B-2H":
            keep[1:] = False
        masks = [a["eligible"] & keep for a in data]
        truth = np.concatenate([(a["truth"] == "bhp")[mask] for a, mask in zip(data, masks)])
        labels = [(a["truth"] == "bhp")[mask] for a, mask in zip(data, masks)]
        for seed in [0] + S:
            probs = [(a["prob"][seed] if seed else baseline)[mask] for a, mask in zip(data, masks)]
            prob = np.concatenate(probs)
            assert len(truth) == len(prob) and np.isfinite(prob).all()
            assert np.all((prob >= 0) & (prob <= 1))
            precision, recall, _ = precision_recall_curve(truth, prob)
            auc0 = roc_auc_score(truth, prob)
            pr = auc(recall, precision)
            ap = average_precision_score(truth, prob)
            brier = np.mean((truth - prob) ** 2)
            bycase = np.array([np.mean((label - p) ** 2) for label, p in zip(labels, probs)])
            roc_case = [
                roc_auc_score(y, p) for y, p in zip(labels, probs) if np.unique(y).size == 2
            ]
            pr_case = [
                average_precision_score(y, p)
                for y, p in zip(labels, probs)
                if np.unique(y).size == 2
            ]
            key = dict(
                reservoir=r, split=group, scope=scope, method="E" if seed else "WT", seed=seed
            )
            binid = np.minimum((prob * 10).astype(int), 9)
            ece = 0
            for k in range(10):
                v = binid == k
                n = int(v.sum())
                pr0 = prob[v].mean() if n else np.nan
                freq = truth[v].mean() if n else np.nan
                if n:
                    ece += n * abs(pr0 - freq) / len(prob)
                bins.append(
                    dict(
                        **key,
                        bin=k + 1,
                        lower=k / 10,
                        upper=(k + 1) / 10,
                        n=n,
                        positive=int(truth[v].sum()),
                        mean_probability=pr0,
                        observed=freq,
                    )
                )
            pred = prob >= 0.5
            tp = int((pred & truth).sum())
            fp = int((pred & ~truth).sum())
            fn = int((~pred & truth).sum())
            out.append(
                dict(
                    **key,
                    n_cases=len(data),
                    n=len(truth),
                    positive=int(truth.sum()),
                    prevalence=truth.mean(),
                    roc_auc=auc0,
                    pr_auc_trapezoid=pr,
                    average_precision=ap,
                    brier=brier,
                    ece_10=ece,
                    mean_probability=prob.mean(),
                    case_brier=bycase.mean(),
                    case_roc_auc=np.mean(roc_case),
                    case_AP=np.mean(pr_case),
                    cases_with_both=len(roc_case),
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    tn=len(truth) - tp - fp - fn,
                    miss_pct=100 * fn / truth.sum(),
                    false_pct=100 * fp / (~truth).sum(),
                    mismatch_pct=100 * (fn + fp) / len(truth),
                )
            )


def reconstruct(rec, r, m, s, cut):
    active = rec["eligible"]
    p0 = rec["preds"][m if m != "E" else "D", s][0]
    low = reg.floors[r]
    assert np.array_equal(p0[~active], rec["p"][~active])
    assert (p0[active] >= low).all()
    assigned = rec["prob"][s] >= cut if m == "E" else p0 <= cut
    control = np.where(active, np.where(assigned, "bhp", "orat"), rec["mode"])
    pressure = np.where(active, np.where(assigned, low, p0), rec["p"])
    former_p, former_m = selected(r, rec, m, s, cut)
    assert np.array_equal(control, former_m)
    assert np.array_equal(pressure[~active], rec["p"][~active])
    assert np.array_equal(control[~active], rec["mode"][~active])
    assert np.array_equal(pressure[active & (~assigned)], p0[active & (~assigned)])
    assert np.all(pressure[active & assigned] == low)
    return pressure, control, former_p, former_m


def score(rec, r, group, m, s, rule, cut):
    p, mode, oldp, oldm = reconstruct(rec, r, m, s, cut)
    if rule == "original":
        for x, y in zip((oldp, mode), rec["preds"][m, s]):
            np.testing.assert_array_equal(x, y)
    if m == "E":
        np.testing.assert_array_equal(p, oldp)
    result = []
    scopes = [("all", slice(None))] + ([("B-2H", 0), ("E-2H", 3)] if r == "Norne" else [])
    for scope, idx in scopes:
        y = rec["y"][idx]
        truth = rec["truth"][idx]
        pc = rec["p"][idx]
        co = rec["mode"][idx]
        current = p[idx]
        states = mode[idx]
        previous = oldp[idx]
        stats = metrics.stats(r, (y, truth), (pc, co), (current, states), "Method")
        old = metrics.stats(
            r, (y, truth), (pc, co), (previous, states), "Method" if m == "E" else "Coarse"
        )
        for c in [
            "main_miss_pct",
            "main_false_pct",
            "main_mismatch_pct",
            "main_miss",
            "main_false",
            "main_mismatch",
        ]:
            np.testing.assert_allclose(stats[c], old[c], atol=0, rtol=0, equal_nan=True)
        if m == "E":
            np.testing.assert_array_equal(current, previous)
        diff = current != previous
        other = ~np.isin(co, ["bhp", "orat"])
        assert np.all(states[diff] == "bhp")
        assert np.all(current[diff] < previous[diff])
        assert not np.any(diff & other)
        assert (
            stats["conflict"]
            == stats["conflict_true_orat"]
            + stats["conflict_true_bhp"]
            + stats["conflict_true_third"]
        )
        if m != "E":
            assert stats["conflict"] == np.count_nonzero(
                (states == "orat") & (current <= reg.floors[r] + metrics.tol[r])
            )
            assert old["conflict"] == stats["conflict"] + np.count_nonzero(
                diff & (previous > reg.floors[r] + metrics.tol[r])
            )
        changed = dict(
            reset_days=int(diff.sum()),
            reset_true_orat=int((diff & (truth == "orat")).sum()),
            reset_true_bhp=int((diff & (truth == "bhp")).sum()),
            reset_abs_sum=np.abs(current - previous).sum(),
            floor_violation=int(((current < reg.floors[r]) & ~other).sum()),
            bhp_above_floor=int(((states == "bhp") & (current > reg.floors[r])).sum()),
            orat_at_floor=int(((states == "orat") & (current == reg.floors[r])).sum()),
            other_changed=int((other & ((current != pc) | (states != co))).sum()),
            changed_modes=int((states != oldm[idx]).sum()),
        )
        assert not any(
            changed[k]
            for k in ["floor_violation", "bhp_above_floor", "other_changed", "changed_modes"]
        )
        result.append(
            dict(
                reservoir=r,
                split=group,
                scope=scope,
                case=rec["c"],
                method=m,
                rule=rule,
                seed=s,
                cutoff=cut,
                pressure_unit="psi" if r == "SPE9" else "bar",
                **{k: stats[k] for k in count_fields + cols},
                **changed,
                **{"previous_" + k: old[k] for k in cols},
            )
        )
    return result


def report_rows(df):
    idx = ["reservoir", "split", "scope", "method", "rule", "seed"]
    fields = cols + ["previous_" + k for k in cols]
    agg = df.groupby(idx, as_index=False).agg(
        n_cases=("case", "nunique"),
        **{k: (k, "mean") for k in fields},
        **{k: (k, "sum") for k in count_fields + extra},
    )
    avg = agg.groupby(idx[:-1], as_index=False).mean(numeric_only=True)
    avg["seed"] = "mean"
    summary = pd.concat([agg, avg], ignore_index=True).sort_values(idx[:-1])
    save("summary", summary)
    return summary


def comparisons(df):
    rows = []
    for ir, r in enumerate(R):
        cases = reg.ids(r, "test")
        n = len(cases)
        indices = np.random.default_rng(20261204 + ir).integers(0, n, (20000, n))
        sub = df.query('reservoir==@r and split=="test" and scope=="all"')
        bycase = sub.groupby(["method", "rule", "case"])[
            cols + ["previous_" + k for k in cols]
        ].mean()
        for m1, r1, m2, r2 in (
            [(m, "locked", "E", "locked") for m in "BCD"]
            + [(m, "locked", "E", "original") for m in "BCD"]
            + [
                ("B", "locked", "D", "locked"),
                ("C", "locked", "D", "locked"),
                ("D", "original", "E", "original"),
            ]
            + [(m, "original", m, "locked") for m in "BCDE"]
            + [(m, "locked", m, "locked") for m in "BCD"]
        ):
            before = m1 == m2 and r1 == r2
            one = bycase.loc[m1, r1].loc[cases]
            two = bycase.loc[m2, r2].loc[cases]
            for key in cols:
                v = (one["previous_" + key if before else key] - two[key]).to_numpy()
                assert np.isfinite(v).all()
                lo, hi = np.quantile(v[indices].mean(1), [0.025, 0.975])
                rows.append(
                    dict(
                        reservoir=r,
                        first=m1 + "_" + r1 + ("_mode_only" if before else ""),
                        second=m2 + "_" + r2,
                        metric=key,
                        first_minus_second=v.mean(),
                        low=lo,
                        high=hi,
                        second_lower=int((v > 0).sum()),
                        equal=int((v == 0).sum()),
                        second_higher=int((v < 0).sum()),
                        n_cases=n,
                    )
                )
    save("paired", pd.DataFrame(rows))


def collect(r, group):
    records = []
    for case in ids(r, group):
        y, truth_mode = truth(case, "fine")
        p, mode = truth(case, "coarse")
        eligible = np.isin(mode, ["bhp", "orat"])
        assert np.isin(truth_mode[eligible], ["bhp", "orat"]).all()
        item = dict(
            c=case, y=y, truth=truth_mode, p=p, mode=mode, eligible=eligible, preds={}, prob={}
        )
        for seed in seeds:
            for method in "BCDE":
                file = root / "comparisons" / group / r / case / f"{method}_{seed}.npz"
                with np.load(file) as z:
                    item["preds"][method, seed] = (z["p"], z["mode"])
                    if method == "E":
                        item["prob"][seed] = z["prob"].astype(float)
        records.append(item)
    return records


def baseline(r):
    votes = np.zeros((len(wells[r]), days[r]), int)
    support = np.zeros_like(votes)
    for c in ids(r, "train"):
        with np.load(root / "cache" / f"{c}.npz") as z:
            support += z["mask"]
            votes += z["mask"] & (z["truth"] == "bhp")
    assert support.min() > 0
    return votes / support


def main():
    verify_predictions()
    out.mkdir(exist_ok=False)
    thresholds = []
    for r in R:
        data = collect(r, "validation")
        for method in "BCDE":
            for seed in seeds:
                thresholds.append(choose(r, data, method, seed))
    assert len(thresholds) == 24
    save("thresholds", pd.DataFrame(thresholds))
    reg.save(out / "threshold_lock.json", dict(grid=thresholds))
    locked = meta(out / "threshold_lock.json")["grid"]
    scores = []
    bins = []
    probs = []
    baseline_scores = []
    for r in R:
        wt = baseline(r)
        for group in ["validation", "test"]:
            data = collect(r, group)
            probstats(r, group, data, wt, probs, bins)
            for rec in data:
                mode = np.where(rec["eligible"], np.where(wt >= 0.5, "bhp", "orat"), rec["mode"])
                for scope, idx in [("all", slice(None))] + ([("B-2H", 0)] if r == "Norne" else []):
                    result = metrics.control(rec["truth"][idx], mode[idx], "main_")
                    baseline_scores.append(
                        dict(reservoir=r, split=group, scope=scope, case=rec["c"], **result)
                    )
                for row in locked:
                    if row["reservoir"] != r:
                        continue
                    for rule, key in [("original", "default"), ("locked", "cutoff")]:
                        scores.extend(
                            score(rec, r, group, row["method"], row["seed"], rule, row[key])
                        )
    frame = pd.DataFrame(scores)
    save("case_scores", frame)
    report_rows(frame)
    comparisons(frame)
    save("classification", pd.DataFrame(probs))
    save("calibration", pd.DataFrame(bins))
    save("well_day_baseline", pd.DataFrame(baseline_scores))


if __name__ == "__main__":
    main()
