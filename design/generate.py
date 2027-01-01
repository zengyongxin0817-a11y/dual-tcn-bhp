"""Rebuild plans from control schedules only. Run with python generate.py [output_dir]."""

import sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import qmc

root = Path(__file__).resolve().parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else root.parent / "work/plans"
out.mkdir(exist_ok=False, parents=True)


def load(name):
    return pd.read_csv(root / "input" / f"{name}.csv", float_precision="round_trip")


def export(t, name):
    t.to_csv(out / (name + ".csv"), index=False, lineterminator="\n")


def names(prefix, n):
    return [f"{prefix}{i:02d}" for i in range(1, n + 1)]


def digest(v):
    return hashlib.sha256(",".join(f"{float(i):.6f}" for i in v).encode()).hexdigest()


def vectors(df, rate):
    return df.pivot(index="case", columns=["well", "stage"], values=rate).sort_index(axis=1)


S, N = map(load, ["S", "N"])
S0 = ["S14", "S13", "S15", "S09", "S16", "S02", "S07", "S03"]
SD = sorted(set(S.case) - set(S0))
sw = ["PRODU" + str(i) for i in range(2, 27)]
nw = ["B-2H", "B-3H", "D-2H", "E-2H"]

# Augment each well-stage to 16 levels, using the ranks of a new scrambled Sobol block.
levels = np.rint(np.linspace(100, 1500, 16)).astype(int)
sk = "target_stb_d"
s8 = (
    S.pivot(index="case", columns=["well", "stage"], values="rate_stratum")
    .loc[S0, pd.MultiIndex.from_product([sw, range(1, 6)])]
    .to_numpy()
    - 1
)
complement = np.array([np.setdiff1d(np.arange(16), x) for x in s8.T]).T
assert complement.shape == (8, 125)


def strata(k, seed, bins):
    return (qmc.Sobol(d=125, scramble=True, rng=seed).random_base2(k) * bins).astype(int)


sadd = np.take_along_axis(complement, strata(3, 2026122801, 8), axis=0)
st = np.concatenate(
    [
        sadd,
        strata(4, 2026122802, 16),
        strata(5, 2026122806, 16),
        strata(6, 2026122807, 16),
        strata(6, 2026122803, 16),
    ]
)


def checklevels(arr, nlevels=16):
    expected = np.repeat(np.arange(nlevels), len(arr) // nlevels)
    assert np.all(np.sort(arr, axis=0) == expected[:, None])


checklevels(np.vstack([s8, st[:8]]))
checklevels(np.vstack([s8, st[:24]]))
for b in (64, 128):
    checklevels(np.vstack([s8, st[: b - 8]]))
checklevels(st[120:])
sx = names("X", 120)
sy = names("Y", 64)
rows = []
for case, v in zip(sx + sy, st):
    for j, well in enumerate(sw):
        offset = 10 * (j % 5)
        ends = [0, 150 + offset, 300 + offset, 540 + offset, 720 + offset, 900]
        for k, l in enumerate(v.reshape(25, 5)[j]):
            rows.append([case, well, k + 1, ends[k] + 1, ends[k + 1], levels[l], l + 1])
snew = pd.DataFrame(rows, columns=S.columns)
sall = pd.concat([S, snew], ignore_index=True)
assert (levels[sall.rate_stratum.to_numpy() - 1] == sall[sk].to_numpy()).all()
assert len(sall) == 25000
# Recover the first eight Norne points exactly, then extend the same sequence.
bounds = load("bounds").set_index("well").loc[nw]
low = bounds.target_lower_sm3_day.to_numpy()
high = bounds.target_upper_sm3_day.to_numpy()


def ns(k, seed):
    return 0.25 + 0.5 * qmc.Sobol(d=12, scramble=True, rng=seed).random_base2(k).reshape(-1, 3, 4)


def rate(f):
    return np.round(low + f * (high - low), 6)


ntrain = ns(6, 2026120501)
assert np.array_equal(rate(ntrain[:8]).ravel(), N.orat_sm3_day.to_numpy()[:96])
assert len(N) == 96
nv, nt = ns(3, 2026122804), ns(5, 2026122805)
for v in [ntrain[:8], ntrain[:16], ntrain[:32], ntrain, nv, nt]:
    checklevels(((v.reshape(len(v), -1) - 0.25) * 2 * len(v)).astype(int), len(v))
nx = names("R", 56)
nd = names("D", 8)
ny = names("T", 32)
rows = []
for case, v in zip(nx + nd + ny, np.concatenate([ntrain[8:], nv, nt])):
    for k in range(3):
        for j, well in enumerate(nw):
            rows.append(
                [
                    case,
                    k + 1,
                    k * 60 + 1,
                    k * 60 + 60,
                    well,
                    rate(v)[k, j],
                    v[k, j],
                    60.0,
                    4000000.0,
                    8000.0,
                ]
            )
nnew = pd.DataFrame(rows, columns=N.columns)
nall = pd.concat([N[N.case.isin(names("N", 8))], nnew], ignore_index=True)
assert len(nall) == 1248 and nall.range_quantile.between(0.25, 0.75).all()
assert (nall.bhp_floor_bara == 60).all()
manifest = []
curves = []
for reservoir, full, new, old, train, dev, test, target, stages, days in [
    ("SPE9", sall, snew, S, S0 + sx, SD, sy, sk, 5, 900),
    ("Norne", nall, nnew, N, names("N", 8) + nx, nd, ny, "orat_sm3_day", 3, 180),
]:
    data = pd.concat([old, new], ignore_index=True)
    vec = vectors(data, target)
    assert not vec.isna().any().any()
    assert len(vec) == len(old.case.unique()) + len(new.case.unique())
    assert len(set(map(digest, vec.values))) == len(vec)
    assert len(train + dev + test) == len(set(train + dev + test)) == full.case.nunique()
    for (_, well), g in full.groupby(["case", "well"]):
        assert list(g.stage) == list(range(1, stages + 1))
        assert (
            list(g.first_day) == [1] + list(g.last_day.values[:-1] + 1)
            and g.last_day.iloc[-1] == days
        )
    for group, cs in [("train", train), ("validation", dev), ("test", test)]:
        for rank, case in enumerate(cs, 1):
            manifest.append(
                [
                    reservoir,
                    case,
                    group,
                    rank,
                    "new" if case in set(new.case) else "reuse",
                    digest(vec.loc[case]),
                ]
            )
    for b in [8, 16, 32, 64, 128]:
        if b <= len(train):
            curves.append([reservoir, b, ";".join(train[:b]), ";".join(dev)])
    export(full, reservoir + "_schedules")
    print(
        reservoir,
        "train/validation/test",
        len(train),
        len(dev),
        len(test),
        "new",
        new.case.nunique(),
        "unique including archives",
        len(vec),
    )
export(
    pd.DataFrame(
        manifest, columns=["reservoir", "case", "split", "rank", "source", "rate_vector_sha256"]
    ),
    "splits",
)
export(
    pd.DataFrame(curves, columns=["reservoir", "budget", "train", "validation"]), "learning_curve"
)

rows = []
for name, b, train, valid in curves:
    n = b * (25 if name == "SPE9" else 4)
    per_round = 25 * b
    steps = 30 * (per_round // 10)
    assert per_round % 10 == 0 and steps == 600 * (b // 8)
    rows.append(
        [
            name,
            b,
            n,
            30,
            per_round,
            10,
            steps,
            steps * 10 / n,
            600,
            17,
            29,
            43,
            int(b == (128 if name == "SPE9" else 64)),
        ]
    )
export(
    pd.DataFrame(
        rows,
        columns=[
            "reservoir",
            "budget",
            "trajectories",
            "rounds",
            "samples_per_round",
            "batch_size",
            "steps_per_network",
            "avg_uses_per_trajectory",
            "diagnostic_step",
            "seed_1",
            "seed_2",
            "seed_3",
            "primary",
        ],
    ),
    "training_budget",
)

# Compare all five products to the archived schedule design.
import json

for name, sha in json.loads((root / "expected.json").read_bytes()).items():
    if hashlib.sha256((out / name).read_bytes()).hexdigest() != sha:
        raise ValueError(f"Plan mismatch: {name}")
print("All five plan hashes match.")
