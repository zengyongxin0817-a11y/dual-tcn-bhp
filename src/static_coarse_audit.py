"""Audit Norne coarsening on published ECL/OPM geometric operators.

Only a steady pressure-network diagnostic. No black-oil coarse model is built.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd

from ecl_binary import arrays

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "work/inputs/opm/norne"
OUT = ROOT / "audit"
REGIONS = ("PVTNUM", "SATNUM", "EQLNUM", "FLUXNUM")


def fault_faces(dims):
    path = DECK / "INCLUDE/FAULT/FAULT_JUN_05.INC"
    keys = {}
    regex = re.compile(r"'([^']+)'\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+'([^']+)'")
    for raw in path.read_text(encoding="latin-1").splitlines():
        m = regex.search(raw.split("--", 1)[0])
        if not m:
            continue
        name = m[1]
        ranges = [range(int(m[i]) - 1, int(m[i + 1])) for i in (2, 4, 6)]
        direction = m[8].upper()
        axis = "XYZ".index(direction[0])
        sign = -1 if "-" in direction else 1
        for i in ranges[0]:
            for j in ranges[1]:
                for k in ranges[2]:
                    old = [i, j, k]
                    new = old.copy()
                    new[axis] += sign
                    if 0 <= new[axis] < dims[axis]:
                        key = tuple(
                            sorted(np.ravel_multi_index(np.array([old, new]).T, dims, order="F"))
                        )
                        keys.setdefault(key, set()).add(name)
    return keys


def load_operator(source):
    base = DECK / source / "NORNE_ATW2013"
    grid = dict(arrays(base.with_suffix(".EGRID")))
    init = dict(arrays(base.with_suffix(".INIT")))
    dims = tuple(int(x) for x in grid["GRIDHEAD"][1:4])
    whole = np.flatnonzero(grid["ACTNUM"] > 0)
    lookup = np.full(np.prod(dims), -1, dtype=int)
    lookup[whole] = np.arange(len(whole))
    xyz = np.array(np.unravel_index(whole, dims, order="F")).T
    pv = init["PORV"][whole].astype(float)
    faults = fault_faces(dims)
    vals = []
    ends = []
    flags = []
    kinds = []
    discard = {}
    for ai, key in enumerate(("TRANX", "TRANY", "TRANZ")):
        src = np.flatnonzero((xyz[:, ai] < dims[ai] - 1) & (init[key] > 0))
        gt = whole[src] + np.prod(dims[:ai], dtype=int)
        dst = lookup[gt]
        good = dst >= 0
        discard[key] = int((~good).sum())
        vals.extend(init[key][src[good]].astype(float))
        ends.extend(zip(src[good], dst[good]))
        flags.extend((int(i), int(j)) in faults for i, j in zip(whole[src[good]], gt[good]))
        kinds.extend([key] * int(good.sum()))
    li, ri = grid["NNC1"] - 1, grid["NNC2"] - 1
    tr = init["TRANNNC"].astype(float)
    assert tr.shape == li.shape == ri.shape
    good = (lookup[li] >= 0) & (lookup[ri] >= 0) & (tr > 0) & (li != ri)
    discard["NNC_total"] = len(tr)
    discard["NNC_nonpositive_or_unusable"] = int((~good).sum())
    ends.extend(zip(lookup[li[good]], lookup[ri[good]]))
    vals.extend(tr[good])
    flags.extend(tuple(sorted([int(i), int(j)])) in faults for i, j in zip(li[good], ri[good]))
    kinds.extend(["NNC"] * int(good.sum()))
    edges = pd.DataFrame(ends, columns=["left", "right"])
    edges["kind"] = kinds
    return whole, xyz, pv, edges, init, discard
