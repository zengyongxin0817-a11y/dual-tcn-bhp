"""Read frozen mode arrays; no model execution. ORAT=1, BHP=2, LRAT=3."""

import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1] / "work/figures/chapter03_3"
reservoirs = ["SPE9", "Norne"]
methods = ["Coarse", "17", "29", "43"]
fields = ["miss_pct", "false_alarm_pct", "mode_mismatch_pct", "conflict_pct"]


def summarize(data, res):
    m = data[res + "modes"]
    f = m[:, 0, None]
    p = m[:, 1:]
    mat = data[res + "mat"]
    cl = data[res + "conflict"]
    assert np.all(np.isin(m, [1, 2, 3]))
    # Pool raw counts only for the cross-tabulations (unique fine wells x days at left).
    raw = mat[:, 0].sum(0)
    net = mat[:, 1:].sum((0, 1))
    n = raw.sum(1)
    assert np.array_equal(net.sum(1), 3 * n)
    assert np.all(np.array([np.sum(f == i) for i in (1, 2, 3)]) == n)
    if res == "Norne":
        assert np.all(p[:, 1:][np.repeat((p[:, 0:1] == 3), 3, axis=1)] == 3)
        assert np.array_equal(n, [19155, 3881, 4])
        assert np.where((f[:, 0] == 2).any((0, 2)))[0].tolist() == [0]

    def count(x):
        return x.sum((2, 3))

    def rate(x, y):
        return 100.0 * count(x) / count(y)

    pos = f == 2
    neg = ~pos
    assert np.all(count(pos) > 0) and np.all(count(neg) > 0)
    rates = np.stack(
        [
            rate(pos & (p != 2), pos),
            rate(neg & (p == 2), neg),
            100.0 * (p != f).mean((2, 3)),
            100.0 * cl.mean((2, 3)),
        ],
        -1,
    )
    means = np.stack([rates[:, 0], rates[:, 1:].mean(1)], axis=1)
    delta = means[:, 0] - means[:, 1]
    outcomes = np.stack([(delta > 0).sum(0), (delta == 0).sum(0), (delta < 0).sum(0)], axis=1)
    i, j = data[res + "ij"]
    assert np.all(np.isin(m[i, :, j], [1, 2]))
    assert np.array_equal(data[res + "prob"] >= 0.5, m[i, 2:, j] == 2)
    return np.stack([raw, net]), rates, means, outcomes


def write(fn, cols, rows):
    with (root / fn).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


if __name__ == "__main__":
    d = np.load(root / "inputs.npz")
    allrates = []
    matrix = []
    table = []
    pairs = []
    trajectories = []
    for r in reservoirs:
        cm, v, s, b = summarize(d, r)
        for j, tag in enumerate(["Coarse", "Dual TCN"]):
            table.append([r, tag, *s[:, j].mean(0)])
            for k, label in enumerate(["ORAT", "BHP", "LRAT"]):
                nr = cm[j, k].sum()
                if nr:
                    matrix.append(
                        [
                            r,
                            tag,
                            label,
                            int(cm[0, k].sum()),
                            nr,
                            *cm[j, k],
                            *list(cm[j, k] * 100 / nr),
                        ]
                    )
        for k, name in enumerate(fields):
            pairs.append([r, name, *b[k], len(s)])
        for i, c in enumerate(d[r + "cases"]):
            for j, tag in enumerate(methods):
                allrates.append([r, c, tag, *v[i, j]])
        print(r, "case rates", s.mean(0).round(5), "paired outcomes", b)
        ii, jj = d[r + "ij"]
        hist = d[r + "modes"][ii, :, jj]
        P = d[r + "p"]
        p = d[r + "prob"]
        for k in range(hist.shape[-1]):
            trajectories.append(
                [
                    r,
                    d[r + "cases"][ii],
                    d[r + "wells"][jj],
                    k + 1,
                    *P[:, k],
                    *p[:, k],
                    *["ORAT BHP LRAT".split()[x - 1] for x in hist[:, k]],
                ]
            )
        print(
            r,
            "control mismatches from retained LRAT (%)",
            100 * cm[1, 0, 2] / (cm[1].sum() - np.trace(cm[1])),
        )
        print("pressure-mode conflicts per seed", d[r + "conflict"].sum((0, 2, 3)))
    write("Table3.csv", ["reservoir", "method"] + fields, table)
    write("case_rates.csv", ["reservoir", "case", "branch_or_seed"] + fields, allrates)
    write("paired_counts.csv", ["reservoir", "metric", "lower", "equal", "higher", "n"], pairs)
    write(
        "confusion.csv",
        [
            "reservoir",
            "method",
            "fine_mode",
            "unique_well_days",
            "records",
            "ORAT",
            "BHP",
            "LRAT",
            "ORAT_pct",
            "BHP_pct",
            "LRAT_pct",
        ],
        matrix,
    )
    write(
        "selected.csv",
        ["reservoir", "case", "well", "day"]
        + ["bhp_" + x for x in ["fine", "coarse", "17", "29", "43"]]
        + ["prob_" + x for x in methods[1:]]
        + ["mode_" + x for x in ["fine", "coarse", "17", "29", "43"]],
        trajectories,
    )
