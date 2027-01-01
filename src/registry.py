from pathlib import Path
import hashlib, json, datetime
import numpy as np, pandas as pd

project = Path(__file__).resolve().parents[1]
root = project / "work"
plans = root / "plans"
qualified = root / "norne"


def sha(f):
    h = hashlib.sha256()
    with f.open("rb") as z:
        for x in iter(lambda: z.read(1024 * 1024), b""):
            h.update(x)
    return h.hexdigest()


def read(f):
    return pd.read_csv(f, float_precision="round_trip")


def meta(f):
    return json.loads(f.read_bytes())


def check(f, h):
    if sha(f) != h:
        raise ValueError(f"Hash mismatch {f}")


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(f, obj):
    tmp = f.with_suffix(f.suffix + ".tmp")
    if f.exists():
        raise FileExistsError(f)
    with tmp.open("x", encoding="utf-8") as dst:
        json.dump(obj, dst, indent=2, ensure_ascii=False)
    tmp.rename(f)


splits = read(plans / "splits.csv").set_index("case", verify_integrity=True)
curve = read(plans / "learning_curve.csv")
budgets = read(plans / "training_budget.csv")
reservoirs = ["SPE9", "Norne"]
wells = {
    "SPE9": ["PRODU" + str(i) for i in range(2, 27)],
    "Norne": ["B-2H", "B-3H", "D-2H", "E-2H"],
}
days = {"SPE9": 900, "Norne": 180}
floors = {"SPE9": 1000.0, "Norne": 60.0}
scale = {"SPE9": 100.0, "Norne": 6.894757293168361}
seeds = [17, 29, 43]


def ids(res, group):
    return list(splits.query("reservoir==@res and split==@group").sort_values("rank").index)


def folder(case, grid):
    s = splits.loc[case]
    assert grid in ("coarse", "fine")
    return root / "runs" / s.reservoir / case / grid


def guard(case, grid):
    if splits.loc[case, "split"] == "test" and grid == "fine":
        gate = root / "release_gate.json"
        if not gate.exists():
            raise PermissionError("Test reference locked")
        check(root / "test_predictions.json", meta(gate)["predictions"])


def fileset(case, grid):
    res = splits.loc[case, "reservoir"]
    names = (
        ["daily.csv", "accepted_steps.csv", "material_balance.csv", "timing.csv"]
        if res == "SPE9"
        else [
            "report_ends.csv",
            "accepted_steps.csv",
            "material_balance.csv",
            "target_assembly.csv",
            "summary.toml",
        ]
    )
    if grid == "coarse":
        names += ["layer_daily.csv.gz", "qc.csv" if res == "SPE9" else "qc.json"]
    return names


def checkplan(case, grid):
    guard(case, grid)
    res = splits.loc[case, "reservoir"]
    d = folder(case, grid)
    col, rate, limit, pressure, mode = (
        ("daily.csv", "target_stb_d", "bhp_limit_psia", "bhp_psia", "active_control")
        if res == "SPE9"
        else (
            "report_ends.csv",
            "plan_orat_sm3_day",
            "pressure_floor_bara",
            "bhp_bara",
            "actual_control",
        )
    )
    x = read(d / col)
    x = x[x.well.isin(wells[res]) & np.isclose(x.day, x.day.round(), atol=1e-8, rtol=0)].copy()
    x.day = x.day.round().astype(int)
    assert len(x) == len(wells[res]) * days[res]
    x = x.set_index(["well", "day"], verify_integrity=True).loc[
        pd.MultiIndex.from_product([wells[res], range(1, days[res] + 1)])
    ]
    frame = read(plans / (res + "_schedules.csv"))
    target = frame[frame.case == case]
    key = "target_stb_d" if res == "SPE9" else "orat_sm3_day"
    vec = target.sort_values(["well", "stage"])[key]
    assert (
        hashlib.sha256(",".join(f"{val:.6f}" for val in vec).encode()).hexdigest()
        == splits.loc[case, "rate_vector_sha256"]
    )
    for row in target.itertuples():
        actual = x.loc[row.well].iloc[row.first_day - 1 : row.last_day]
        np.testing.assert_allclose(actual[rate], getattr(row, key), rtol=0, atol=1e-8)
    assert np.allclose(x[limit], floors[res], atol=1e-8, rtol=0)
    assert np.isfinite(x[pressure]).all() and x[pressure].min() >= floors[res] - (
        2 if res == "SPE9" else 0.01
    )
    assert x[mode].notna().all()
    return x
