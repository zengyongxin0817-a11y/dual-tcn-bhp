import numpy as np
import pandas as pd
from registry import budgets, ids, meta, reservoirs, root, seeds
from features import labels, normalize, raw
from networks import heads, model, path, predict
from metrics import stats


def nets(r, b, s, step):
    return [model(path(r, b, s, h, step)) for h in heads]


def budgets_for(r):
    return list(budgets[budgets.reservoir == r].budget)


def scaler(r, b):
    info = meta(root / "models" / r / str(b) / "inputs.json")
    return np.array(info["mu"]), np.array(info["std"])


def validation():
    if (root / "validation.csv").exists():
        raise FileExistsError("validation.csv")
    rows = []
    for r in reservoirs:
        cases = ids(r, "validation")
        data = {c: raw(c) for c in cases}
        ref = {c: labels(c) for c in cases}
        for c in cases:
            co = data[c][2:]
            rows.append(
                dict(
                    reservoir=r,
                    case=c,
                    budget=0,
                    seed=0,
                    step="coarse",
                    **stats(r, ref[c], co, co, "Coarse"),
                )
            )
        for b in budgets_for(r):
            for s in seeds:
                for step in ["final", "600"]:
                    models = nets(r, b, s, step)
                    for c in cases:
                        x, w, p, co = data[c]
                        z = predict(r, models, normalize(x, w, *scaler(r, b)), w, p, co)
                        rows.append(
                            dict(
                                reservoir=r,
                                case=c,
                                budget=b,
                                seed=s,
                                step=step,
                                **stats(r, ref[c], (p, co), (z["p"], z["mode"]), "Method"),
                            )
                        )
    df = pd.DataFrame(rows)
    assert len(df) == 448
    df.to_csv(root / "validation.csv", index=False)
