"""Run in a fresh work directory. All schedules are grouped by the locked split."""

import argparse
import time
import numpy as np
import pandas as pd
from registry import (
    root,
    splits,
    seeds,
    wells,
    scale,
    reservoirs,
    ids,
    sha,
    check,
    save,
    meta,
    stamp,
    guard,
)
from features import raw, normalize
from metrics import stats
from score import truth, simulation
import score
from prepare import inputs, archive, cache
from train import fit, atomic_torch
from networks import batches, tensors, heads, predict
import torch
from torch.nn import functional as F
from validation import validation, nets, scaler, budgets_for
from ablation import make_net, forward, pool, ablation_inputs, bud
from decision import simple
import paired


def fit_all():
    for r in reservoirs:
        for c in ids(r, "train"):
            cache(c)
        for b in budgets_for(r):
            x, w, y, codes, mask = inputs(r, b)
            a, weights = tensors(x, w)
            targets = {"residual": torch.from_numpy(y), "classifier": torch.from_numpy(codes)}
            for seed in seeds:
                order = batches(r, b, seed)
                archive(
                    root / "models" / r / str(b) / f"{seed}_order.npz",
                    order=order,
                    uses=np.bincount(order.ravel()),
                )
                for head in heads:
                    fit(r, b, seed, head, order, (a, weights, targets, torch.from_numpy(mask)))
            del a, weights, x, w, y, codes, mask, targets
    validation()
    seal_models()


def seal_models():
    paths = [p for p in (root / "models").rglob("*") if p.is_file()]
    for r in reservoirs:
        for b in budgets_for(r):
            for seed in seeds:
                for head in heads:
                    f = root / "models" / r / str(b) / f"{head}_{seed}.json"
                    for name, digest in meta(f)["files"].items():
                        check(f.parent / name, digest)
    save(root / "models_lock.json", {p.relative_to(root).as_posix(): sha(p) for p in paths})


def verify_models():
    for rel, digest in meta(root / "models_lock.json").items():
        check(root / rel, digest)


def fit_comparisons():
    verify_models()
    for r in reservoirs:
        features, targets, mask = ablation_inputs(r)
        dest = root / "ablation" / r
        dest.mkdir(parents=True, exist_ok=False)
        for s in seeds:
            order = batches(r, bud[r], s)
            for m in ("B", "C"):
                torch.manual_seed(s)
                net = make_net(m)
                opt = torch.optim.Adam(net.parameters(), lr=0.003)
                for epoch in order:
                    for batch in epoch:
                        ix = torch.from_numpy(batch)
                        opt.zero_grad(set_to_none=True)
                        out = forward(m, net, features[m][ix])
                        y = targets[ix]
                        if r == "Norne":
                            keep = mask[ix]
                            out, y = out[keep], y[keep]
                        loss = F.l1_loss(out, y)
                        assert torch.isfinite(loss)
                        loss.backward()
                        opt.step()
                atomic_torch(net.state_dict(), dest / f"{m}_{s}.pt")


def predict_test():
    verify_models()
    if (root / "release_gate.json").exists():
        raise FileExistsError("Predictions already locked")
    timings = []
    files = {}
    for r in reservoirs:
        bank = {(b, s): nets(r, b, s, "final") for b in budgets_for(r) for s in seeds}
        scales = {b: scaler(r, b) for b in budgets_for(r)}
        for c in ids(r, "test"):
            dest = root / "predictions" / r / c
            start = time.perf_counter()
            x, w, p, co = raw(c)
            feature = time.perf_counter() - start
            for b in budgets_for(r):
                start = time.perf_counter()
                v = normalize(x, w, *scales[b])
                norm = time.perf_counter() - start
                for s in seeds:
                    f = dest / f"{b}_{s}.npz"
                    start = time.perf_counter()
                    z = predict(r, bank[b, s], v, w, p, co)
                    inference = time.perf_counter() - start
                    archive(f, **z)
                    files[f.relative_to(root).as_posix()] = sha(f)
                    timings.append(
                        dict(
                            case=c,
                            reservoir=r,
                            budget=b,
                            seed=s,
                            feature_s=feature,
                            normalization_s=norm,
                            inference_s=inference,
                        )
                    )
    assert len(files) == 1344
    pd.DataFrame(timings).to_csv(root / "inference_times.csv", index=False)
    save(root / "test_predictions.json", {"files": files})
    save(
        root / "release_gate.json",
        dict(
            utc=stamp(),
            predictions=sha(root / "test_predictions.json"),
            models=sha(root / "models_lock.json"),
            records=len(files),
        ),
    )


def verify_predictions():
    check(root / "models_lock.json", meta(root / "release_gate.json")["models"])
    verify_models()
    guard(ids("SPE9", "test")[0], "fine")
    files = meta(root / "test_predictions.json")["files"]
    assert len(files) == 1344
    for k, v in files.items():
        check(root / k, v)


def comparisons():
    verify_predictions()
    for r in reservoirs:
        bank = {}
        for m in ["B", "C"]:
            for s in seeds:
                net = make_net(m)
                net.load_state_dict(
                    torch.load(
                        root / "ablation" / r / f"{m}_{s}.pt", map_location="cpu", weights_only=True
                    )
                )
                bank[m, s] = net.eval()
        for split in ["validation", "test"]:
            for c in ids(r, split):
                x, w, p, co = raw(c)
                pooled, whole = pool(x, w, r)
                v = normalize(x, w, *scaler(r, bud[r]))
                dest = root / "comparisons" / split / r / c
                for s in seeds:
                    if split == "test":
                        with np.load(root / "predictions" / r / c / f"{bud[r]}_{s}.npz") as f:
                            z = {k: f[k] for k in f.files}
                    else:
                        z = predict(r, nets(r, bud[r], s, "final"), v, w, p, co)
                    archive(dest / f"E_{s}.npz", **z)
                    outputs = {"D": simple(r, z["j"], p, co)}
                    with torch.inference_mode():
                        for m, a in [("B", pooled), ("C", whole)]:
                            y = torch.cat(
                                [
                                    forward(m, bank[m, s], a[i])
                                    for i in torch.arange(len(a)).split(10)
                                ]
                            )
                            outputs[m] = simple(
                                r, p + y.numpy().astype("float64") * scale[r], p, co
                            )
                    for m, (pressure, mode) in outputs.items():
                        archive(dest / f"{m}_{s}.npz", p=pressure, mode=mode)


def evaluate():
    verify_predictions()
    records = []
    for r in reservoirs:
        for c in ids(r, "test"):
            ref, co = truth(c, "fine"), truth(c, "coarse")
            arms = [(0, 0, co)]
            for b in budgets_for(r):
                for s in seeds:
                    with np.load(root / "predictions" / r / c / f"{b}_{s}.npz") as f:
                        arms.append((b, s, (f["p"], f["mode"])))
            for b, s, pred in arms:
                subset = [("ALL", slice(None))] + list(zip(wells[r], range(len(wells[r]))))
                subset.extend(
                    ("exclude_" + w, np.arange(len(wells[r])) != j) for j, w in enumerate(wells[r])
                )
                for well, index in subset:
                    sub = lambda a: tuple(x[index] for x in a)
                    result = stats(r, sub(ref), sub(co), sub(pred), "Method" if b else "Coarse")
                    records.append(dict(reservoir=r, case=c, budget=b, seed=s, well=well, **result))
    frame = pd.DataFrame(records)
    assert len(frame) == 55968
    frame.to_csv(root / "scores.csv", index=False)
    score.paired(frame).to_csv(root / "paired.csv", index=False)
    print("Main scores:", len(frame))


def compare_scores():
    verify_predictions()
    rows = []
    for r in reservoirs:
        for group in ["validation", "test"]:
            for c in ids(r, group):
                ref, co = truth(c, "fine"), truth(c, "coarse")
                arms = [("A", 0, co)]
                for m in "BCDE":
                    for s in seeds:
                        with np.load(root / "comparisons" / group / r / c / f"{m}_{s}.npz") as f:
                            arms.append((m, s, (f["p"], f["mode"])))
                for m, s, pred in arms:
                    for well, index in [("ALL", slice(None))] + list(
                        zip(wells[r], range(len(wells[r])))
                    ):
                        sub = lambda a: tuple(x[index] for x in a)
                        result = stats(
                            r, sub(ref), sub(co), sub(pred), "Method" if m == "E" else "Coarse"
                        )
                        rows.append(
                            dict(
                                reservoir=r,
                                group=group,
                                case=c,
                                well=well,
                                method=m,
                                seed=s,
                                **result,
                            )
                        )
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "comparison_scores.csv", index=False)
    paired.paired(frame).to_csv(root / "comparison_pairs.csv", index=False)


def timings():
    data = pd.read_csv(root / "inference_times.csv", float_precision="round_trip")
    records = []
    for c, table in data.groupby("case"):
        values = simulation(c)
        for row in table.to_dict("records"):
            row.update(values)
            row["online_s"] = sum(
                row[k] for k in ["coarse_wall_s", "feature_s", "normalization_s", "inference_s"]
            )
            row["cold"] = c in ("Y01", "Y47", "Y48", "T01")
            records.append(row)
    pd.DataFrame(records).to_csv(root / "timing.csv", index=False)
    fit_rows = []
    sim_rows = []
    for r in reservoirs:
        for c in ids(r, "train"):
            t = simulation(c)
            for g in ("coarse", "fine"):
                sim_rows.append(
                    dict(
                        reservoir=r,
                        case=c,
                        grid=g,
                        reuse=splits.loc[c, "source"] == "reuse",
                        wall_s=t[g + "_wall_s"],
                    )
                )
        for b in budgets_for(r):
            f = root / "models" / r / str(b)
            for head in heads:
                for s in seeds:
                    m = meta(f / f"{head}_{s}.json")
                    fit_rows.append(
                        dict(
                            reservoir=r,
                            budget=b,
                            seed=s,
                            head=head,
                            steps=m["steps"],
                            fit_s=m["fit_s"],
                            reused=b == 8,
                            prep_s=meta(f / "inputs.json")["seconds"],
                        )
                    )
    pd.DataFrame(fit_rows).to_csv(root / "fit.csv", index=False)
    pd.DataFrame(sim_rows).to_csv(root / "training_simulation.csv", index=False)


def main():
    tasks = {
        "train": fit_all,
        "predict": predict_test,
        "score": evaluate,
        "train-controls": fit_comparisons,
        "predict-controls": comparisons,
        "score-controls": compare_scores,
        "timings": timings,
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=tasks)
    tasks[parser.parse_args().task]()


if __name__ == "__main__":
    main()
