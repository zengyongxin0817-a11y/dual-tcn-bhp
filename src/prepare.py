import numpy as np
import pandas as pd
import time
from registry import (
    check,
    curve,
    days,
    floors,
    ids,
    meta,
    project,
    root,
    save,
    scale,
    sha,
    splits,
    stamp,
    wells,
)
from features import labels, normalize, raw, rows


def archive(f, **arrays):
    if f.exists():
        raise FileExistsError(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".partial")
    with tmp.open("xb") as z:
        np.savez(z, **arrays)
    tmp.rename(f)


def source(r, b):
    desc = curve.query("reservoir==@r and budget==@b").iloc[0]
    cases = desc.train.split(";")
    assert cases == ids(r, "train")[:b] and desc.validation.split(";") == ids(r, "validation")
    return cases


def cache(case):
    dest = root / "cache" / f"{case}.npz"
    done = dest.with_suffix(".json")
    if done.exists():
        check(dest, meta(done)["file"])
        assert meta(done)["features"] == sha(project / "src/features.py")
        return
    start = time.perf_counter()
    r = splits.loc[case, "reservoir"]
    assert splits.loc[case, "split"] == "train"
    x, w, p, co = raw(case)
    y, truth = labels(case)
    mask = np.isin(co, ["orat", "bhp"]) & np.isin(truth, ["orat", "bhp"])
    assert (y[truth == "bhp"] - floors[r] < 1e-7).all()
    if r == "SPE9":
        assert mask.all()
    v = rows(x, w)
    mu = v.mean(0)
    sse = np.sum((v - mu) ** 2, axis=0)
    info = dict(
        utc=stamp(),
        case=case,
        features=sha(project / "src/features.py"),
        seconds=time.perf_counter() - start,
        count=len(v),
        mu=mu.tolist(),
        sse=sse.tolist(),
    )
    archive(dest, x=x, w=w, p=p, co=co, y=y, truth=truth, mask=mask)
    save(done, dict(file=sha(dest), **info))


def stats(r, b):
    cases = source(r, b)
    record = [meta(root / "cache" / f"{c}.json") for c in cases]
    n = np.array([t["count"] for t in record])
    means = np.array([t["mu"] for t in record])
    sse = np.array([t["sse"] for t in record])
    mu = np.average(means, axis=0, weights=n)
    std = np.sqrt((sse + (means - mu) ** 2 * n[:, None]).sum(0) / n.sum())
    if b == 8:
        # Original 8-schedule models used the direct reduction, before nested budgets.
        arrays = []
        for case in cases:
            with np.load(root / "cache" / f"{case}.npz") as z:
                arrays.append(z["x"] if r == "SPE9" else rows(z["x"], z["w"]))
        active = np.concatenate(arrays)
        axis = (0, 1, 2) if r == "SPE9" else 0
        frozen = meta(project / "design/scalers_8.json")[r]
        for key, actual in [("mu", active.mean(axis)), ("std", active.std(axis))]:
            np.testing.assert_allclose(actual, frozen[key], rtol=1e-10, atol=1e-16)
        mu, std = np.asarray(frozen["mu"]), np.asarray(frozen["std"])
    assert (std > 0).all() and np.isfinite(std).all()
    return mu, std


def inputs(r, b):
    start = time.perf_counter()
    cases = source(r, b)
    mu, std = stats(r, b)
    size, t = len(wells[r]), days[r]
    x = np.empty((size * b, t, 3 if r == "SPE9" else 9, 16), dtype="float32")
    w = np.empty((size * b, x.shape[2]), dtype="float32")
    target = np.empty((size * b, t), dtype="float32")
    codes = np.empty((size * b, t), dtype="float32")
    mask = np.empty((size * b, t), bool)
    cover = []
    for i, c in enumerate(cases):
        sl = slice(i * size, (i + 1) * size)
        f = root / "cache" / f"{c}.npz"
        check(f, meta(f.with_suffix(".json"))["file"])
        with np.load(f) as z:
            a, wi, truth, eligible = z["x"], z["w"], z["truth"], z["mask"]
            x[sl] = normalize(a, wi, mu, std)
            w[sl] = wi
            target[sl] = (z["y"] - z["p"]) / scale[r]
            codes[sl] = truth == "bhp"
            mask[sl] = eligible
            for j, well in enumerate(wells[r]):
                counts = {k: int((truth[j] == k).sum()) for k in ["orat", "bhp", "lrat"]}
                cover.append(
                    dict(
                        reservoir=r,
                        budget=b,
                        case=c,
                        well=well,
                        eligible=int(eligible[j].sum()),
                        excluded=int((~eligible[j]).sum()),
                        eligible_orat=int((eligible[j] & (truth[j] == "orat")).sum()),
                        eligible_bhp=int((eligible[j] & (truth[j] == "bhp")).sum()),
                        **counts,
                    )
                )
    assert np.isfinite(target).all() and np.isfinite(x).all() and mask.any()
    assert mask.sum() == sum(v["eligible"] for v in cover)
    table = pd.DataFrame(cover)
    assert (table.groupby("well").eligible.sum() > 0).all()
    assert table.eligible_orat.sum() > 0 and table.eligible_bhp.sum() > 0
    if b == 8:
        assert (r == "SPE9" and mask.sum() == 180000) or (r == "Norne" and mask.sum() == 5289)
    path = root / "models" / r / str(b)
    path.mkdir(exist_ok=True, parents=True)
    lock = path / "inputs.json"
    data = {
        "mu": mu.tolist(),
        "std": std.tolist(),
        "cases": cases,
        "sources": {c: sha(root / "cache" / f"{c}.json") for c in cases},
        "coverage": cover,
    }
    if lock.exists():
        old = meta(lock)
        assert all(old[key] == val for key, val in data.items())
    else:
        save(lock, dict(utc=stamp(), seconds=time.perf_counter() - start, **data))
    print(
        stamp(),
        r,
        b,
        "training coverage",
        table[["eligible_orat", "eligible_bhp", "excluded"]].sum().to_dict(),
        flush=True,
    )
    return x, w, target, codes, mask
