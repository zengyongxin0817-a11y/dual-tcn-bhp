"""Norne NOHYST connectivity-preserving partition and flow-equivalent coarse T."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[1] / "work/norne"
from static_coarse_audit import fault_faces, load_operator  # noqa: E402

OUTPUT = ROOT / "coarse"
SOURCE = ROOT / "static"
DIMS = (46, 112, 22)
REGIONS = ("PVTNUM", "SATNUM", "EQLNUM", "FLUXNUM")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def connectivity(a, b, weight, n):
    return coo_matrix((np.r_[weight, weight], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()


def partition():
    # Native JutulDarcy transmissibilities already include relevant simulator multipliers.
    paths = [SOURCE / f"fine_{part}.csv" for part in ("cells", "faces", "completions")]
    cells, faces, completions = map(pd.read_csv, paths)
    assert np.array_equal(cells.cell.to_numpy(), np.arange(1, len(cells) + 1))
    xyz = cells[["i", "j", "k"]].to_numpy(int) - 1
    global_id = np.ravel_multi_index(xyz.T, DIMS, order="F")
    whole, _, _, legacy_edges, init, _ = load_operator("opm-simulation-reference/flow_legacy")
    lookup = np.full(np.prod(DIMS), -1)
    lookup[whole] = np.arange(len(whole))
    assert (lookup[global_id] >= 0).all() and len(whole) == len(cells)
    legacy_nnc = legacy_edges[legacy_edges.kind == "NNC"]
    legacy_nnc_pairs = {
        tuple(sorted(p)) for p in zip(whole[legacy_nnc.left], whole[legacy_nnc.right])
    }
    geo_faults = fault_faces(DIMS)
    a, b = faces.cell_a.to_numpy(int) - 1, faces.cell_b.to_numpy(int) - 1
    T = faces.transmissibility_m3.to_numpy(float)
    assert np.isfinite(T).all() and (T >= 0).all()
    keys = [tuple(sorted(p)) for p in zip(global_id[a], global_id[b])]
    fault = np.array([item in geo_faults for item in keys])
    nnc = (np.abs(xyz[a] - xyz[b]).sum(axis=1) != 1) | np.array(
        [item in legacy_nnc_pairs for item in keys]
    )
    regions = np.column_stack([init[name][lookup[global_id]] for name in REGIONS])
    same_region = (regions[a] == regions[b]).all(axis=1)
    tile = xyz // [2, 2, 1]
    key = np.column_stack([tile, regions])
    _, label = np.unique(key, axis=0, return_inverse=True)
    # Protect every well cell and both ends of fault crossings. Also separate prohibited
    # links whose endpoints otherwise could lie in one coarse component via another route.
    unmergeable = fault | (((T == 0) | nnc) & (label[a] == label[b]))
    protect = np.unique(np.r_[completions.cell.to_numpy(int) - 1, a[unmergeable], b[unmergeable]])
    label[protect] = np.arange(label.max() + 1, label.max() + 1 + len(protect))
    connect = (T > 0) & ~fault & ~nnc & (label[a] == label[b])
    count, group = connected_components(
        connectivity(a[connect], b[connect], T[connect], len(cells))
    )
    assert np.all(group[a[unmergeable | nnc | (T == 0)]] != group[b[unmergeable | nnc | (T == 0)]])
    assert np.all(np.bincount(group)[group[completions.cell - 1]] == 1)
    assert np.isfinite(cells.pv_m3).all() and (cells.pv_m3 > 0).all()
    pp = pd.DataFrame(dict(fine_cell=cells.cell, coarse_cell=group + 1))
    pp.to_csv(OUTPUT / "partition.csv", index=False)
    native_region = pd.DataFrame(regions, columns=REGIONS)
    native_region.insert(0, "fine_cell", cells.cell)
    native_region.insert(1, "coarse_cell", group + 1)
    native_region.to_csv(OUTPUT / "partition_regions.csv", index=False)
    wc = completions.copy()
    wc["coarse_cell"] = group[wc.cell.to_numpy(int) - 1] + 1
    wc["retained_wi_m3"] = wc.wi_m3
    assert (wc.wi_m3 > 0).all() and np.isfinite(wc.wi_m3).all()
    wc.to_csv(OUTPUT / "completion_mapping.csv", index=False)
    info = dict(
        n_fine=len(cells),
        n_coarse=count,
        all_fine_faces=len(T),
        fine_fault_edges=int(fault.sum()),
        fine_nnc_classified_edges=int(nnc.sum()),
        fine_zero_edges=int((T == 0).sum()),
        well_completion_rows=len(wc),
        singleton_completion_cells=int(wc.cell.nunique()),
        coarse_singletons=int((np.bincount(group) == 1).sum()),
        pore_volume_m3=float(cells.pv_m3.sum()),
        pore_volume_aggregation_difference_m3=float(
            np.bincount(group, weights=cells.pv_m3).sum() - cells.pv_m3.sum()
        ),
        protected_merged_count=0,
        wi_preserved=True,
        region_fields=list(REGIONS),
        region_provenance="legacy OPM INIT labels by one-based IJK, mapped to actual NOHYST active cells",
        nnc_provenance="non-IJK adjacent NOHYST connections union published legacy OPM NNC endpoint pairs",
        input_sha256={p.relative_to(ROOT.parent).as_posix(): sha(p) for p in paths},
    )
    (OUTPUT / "partition_audit.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )
    return cells, xyz, a, b, T, fault, nnc, same_region, group, info


def fit_local(nodes, local_a, local_b, local_T, group, xyz, pv, axis, group_a, group_b):
    """No-flow tangential boundaries and fixed pressure on outer cell-centre planes."""
    in_a = group[nodes] == group_a
    in_b = ~in_a
    coord = xyz[nodes, axis]
    wa = pv[nodes[in_a]]
    wb = pv[nodes[in_b]]
    ca = np.average(coord[in_a], weights=wa)
    cb = np.average(coord[in_b], weights=wb)
    if abs(ca - cb) <= 1e-8:
        return None, "centres_same_along_axis"
    left = in_a & (coord == (coord[in_a].min() if ca < cb else coord[in_a].max()))
    right = in_b & (coord == (coord[in_b].max() if ca < cb else coord[in_b].min()))
    free = ~left & ~right
    u = left.astype(float)
    # Use scaled coefficients to avoid small magnitude in the matrix solver.
    scale = float(local_T.max())
    K = np.zeros((len(nodes), len(nodes)))
    t = local_T / scale
    np.add.at(K, (local_a, local_a), t)
    np.add.at(K, (local_b, local_b), t)
    np.add.at(K, (local_a, local_b), -t)
    np.add.at(K, (local_b, local_a), -t)
    if free.any():
        try:
            u[free] = np.linalg.solve(K[np.ix_(free, free)], -K[np.ix_(free, left)].sum(axis=1))
        except np.linalg.LinAlgError:
            return None, "singular_local_problem"
    dp = np.average(u[in_a], weights=wa) - np.average(u[in_b], weights=wb)
    flow = scale * (K @ u)[left].sum()
    if dp <= 1e-10 or not np.isfinite(flow) or flow <= 0:
        return None, "nonpositive_local_drop_or_flow"
    return float(flow / dp), "local_dirichlet"


def coarse_conductance(cells, xyz, a, b, T, fault, nnc, same_region, group):
    pv = cells.pv_m3.to_numpy(float)
    sizes = np.bincount(group)
    cross = group[a] != group[b]
    left = np.minimum(group[a[cross]], group[b[cross]])
    right = np.maximum(group[a[cross]], group[b[cross]])
    n = len(sizes)
    _, starts, freqs = np.unique(np.sort(left * n + right), return_index=True, return_counts=True)
    order = np.argsort(left * n + right, kind="stable")
    cross_rows = np.flatnonzero(cross)[order]
    # Internal edge lists and local cells never need whole-graph scans inside the pair loop.
    adjacency = [[] for _ in range(n)]
    members = [[] for _ in range(n)]
    for j in np.flatnonzero((~cross) & (T > 0)):
        adjacency[group[a[j]]].append(j)
    for k, g in enumerate(group):
        members[g].append(k)
    cases = []
    for start, length in zip(starts, freqs):
        native = cross_rows[start : start + length]
        x, y = sorted((group[a[native[0]]], group[b[native[0]]]))
        raw = T[native].sum()
        positive = native[T[native] > 0]
        fitted = raw
        method = "preserve_zero"
        raw_special = (fault[native] | nnc[native] | ~same_region[native]).any()
        if raw > 0 and raw_special:
            # Keep fault/NNC/phase-region exchange as explicit original calibrated edges.
            method = "preserve_fault_nnc_or_region"
        elif raw > 0 and sizes[x] == sizes[y] == 1:
            method = "preserve_unit_pair"
        elif raw > 0:
            direction = np.abs(xyz[a[positive]] - xyz[b[positive]])
            compatible = np.unique(direction.argmax(axis=1))
            nodes = np.array(members[x] + members[y])
            if len(compatible) == 1:
                indices = np.r_[np.array(adjacency[x] + adjacency[y], dtype=int), positive]
                lookup = {u: j for j, u in enumerate(nodes)}
                la = np.fromiter((lookup[u] for u in a[indices]), dtype=int, count=len(indices))
                lb = np.fromiter((lookup[u] for u in b[indices]), dtype=int, count=len(indices))
                local, method = fit_local(
                    nodes, la, lb, T[indices], group, xyz, pv, int(compatible[0]), x, y
                )
                if local is not None:
                    # A central interface receives the full fine parallel sum at most.
                    # This bound also removes tiny overflows from round-off in homogeneous fixtures.
                    fitted = min(raw, local)
                    if local > raw * (1 + 1e-10):
                        method = "local_dirichlet_parallel_upper_bound"
            else:
                method = "keep_multiple_normals"
        cases.append((x + 1, y + 1, fitted, raw, len(native), method))
    return pd.DataFrame(
        cases,
        columns=[
            "cell_a",
            "cell_b",
            "transmissibility_m3",
            "parallel_transmissibility_m3",
            "fine_face_count",
            "method",
        ],
    )


def solve_flow(adjacency, left, right):
    _, conn = connected_components(adjacency)
    have_a = np.unique(conn[left])
    have_b = np.unique(conn[right])
    both = np.intersect1d(have_a, have_b)
    free = np.isin(conn, both) & ~left & ~right
    stiffness = laplacian(adjacency).tocsr()
    u = np.zeros(len(left))
    u[left] = 1
    u[np.isin(conn, np.setdiff1d(have_a, have_b))] = 1
    if free.any():
        u[free] = spsolve(stiffness[free][:, free], -stiffness[free][:, left].sum(axis=1).A1)
    v = stiffness @ u
    influx = v[left].sum()
    outflux = -v[right].sum()
    assert influx > 0
    return (
        influx,
        abs(influx - outflux) / influx,
        np.max(np.abs(v[free])) / influx if free.any() else 0,
    )


def independent_probes(xyz, a, b, T, group, coarse):
    norm = np.median(T[T > 0])
    fine = connectivity(a[T > 0], b[T > 0], T[T > 0] / norm, len(xyz))
    l, r = coarse.cell_a.to_numpy() - 1, coarse.cell_b.to_numpy() - 1
    coarse_adj = []
    for key in ("parallel_transmissibility_m3", "transmissibility_m3"):
        t = coarse[key].to_numpy()
        coarse_adj.append(connectivity(l[t > 0], r[t > 0], t[t > 0] / norm, group.max() + 1))
    result = []
    for label, coordinates in [
        ("I", xyz[:, 0] // 2),
        ("J", xyz[:, 1] // 2),
        ("diagonal_I_plus_J", xyz[:, 0] // 2 + xyz[:, 1] // 2),
    ]:
        left = coordinates <= np.quantile(coordinates, 0.1, method="nearest")
        right = coordinates >= np.quantile(coordinates, 0.9, method="nearest")
        cg_left = np.bincount(group, weights=left) > 0
        cg_right = np.bincount(group, weights=right) > 0
        assert not np.any(cg_left & cg_right)
        ref = solve_flow(fine, left, right)
        for name, adjac in zip(("parallel", "flow_equivalent"), coarse_adj):
            runs = solve_flow(adjac, cg_left, cg_right)
            result.append(
                dict(
                    probe=label,
                    operator=name,
                    fine_flux_m3=ref[0] * norm,
                    probe_flux_m3=runs[0] * norm,
                    signed_flow_relative_error=runs[0] / ref[0] - 1,
                    fine_boundary_closure=ref[1],
                    coarse_boundary_closure=runs[1],
                    fine_max_balance_fraction=ref[2],
                    coarse_max_balance_fraction=runs[2],
                )
            )
    return pd.DataFrame(result)


def analytic():
    # 1D homogeneous/anisotropic chain centres: coarse separation twice fine spacing.
    ns = np.arange(4)
    x = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
    rows = []
    for case, values, expected in [
        ("uniform_x", np.array([2.0, 2.0, 2.0]), 1.0),
        ("anisotropic_x_high", np.array([10.0, 10.0, 10.0]), 5.0),
        ("layered_series", np.array([2.0, 1.0, 2.0]), 2 / 3),
    ]:
        value, status = fit_local(
            ns,
            np.array([0, 1, 2]),
            np.array([1, 2, 3]),
            values,
            np.array([0, 0, 1, 1]),
            x,
            np.ones(4),
            0,
            0,
            1,
        )
        assert status == "local_dirichlet" and np.isclose(value, expected, rtol=1e-12)
        rows.append(
            dict(test=case, computed_T=value, analytic_T=expected, pass_absolute_tol_1e_12=True)
        )
    # Full partition and coarse-edge behavior for faults and NNCs is tested
    # separately by static_well_audit.py, not inferred from this 1D fixture.
    pd.DataFrame(rows).to_csv(OUTPUT / "analytic_tests.csv", index=False)


def main():
    OUTPUT.mkdir(exist_ok=False, parents=True)
    start = perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--partition-only", action="store_true")
    args = parser.parse_args()
    cells, xyz, a, b, T, fault, nnc, same_region, group, info = partition()
    print(json.dumps(info), flush=True)
    if args.partition_only:
        return
    analytic()
    coarse = coarse_conductance(cells, xyz, a, b, T, fault, nnc, same_region, group)
    assert (coarse.transmissibility_m3 >= 0).all()
    assert (coarse.loc[coarse.parallel_transmissibility_m3 == 0, "transmissibility_m3"] == 0).all()
    coarse.to_csv(OUTPUT / "transmissibility_audit.csv", index=False)
    coarse[["cell_a", "cell_b", "transmissibility_m3"]].to_csv(
        OUTPUT / "transmissibilities.csv", index=False
    )
    print(coarse.method.value_counts().to_string(), flush=True)
    result = independent_probes(xyz, a, b, T, group, coarse)
    result.to_csv(OUTPUT / "independent_static_flux.csv", index=False)
    print(result.to_string(index=False), flush=True)
    info.update(
        coarse_edges=len(coarse),
        startup_wall_s=perf_counter() - start,
        output_sha256={
            n: sha(OUTPUT / n)
            for n in (
                "partition.csv",
                "transmissibilities.csv",
                "independent_static_flux.csv",
                "completion_mapping.csv",
            )
        },
    )
    (OUTPUT / "static_operator_receipt.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
