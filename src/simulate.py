"""Build grids and run the original Julia solvers in an isolated work directory."""

import argparse
import os
import sys
import subprocess
from registry import root, project, reservoirs, ids, meta, check, guard, folder, sha
from fetch import fetch
from pipeline import verify_models, verify_predictions


def julia(res, script, *args):
    project_path = project / "env"
    cmd = [
        os.getenv("JULIA", "julia"),
        "--startup-file=no",
        "--threads=1",
        f"--project={project_path}",
        str(project / "src" / script),
        *map(str, args),
    ]
    env = dict(
        os.environ,
        JULIA_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    subprocess.run(cmd, env=env, check=True)


def build(res):
    fetch()
    if res == "Norne" and not os.environ.get("BHP_STATIC_PYTHON"):
        raise RuntimeError("Set BHP_STATIC_PYTHON to the Python 3.12 static environment.")
    if res == "SPE9":
        (root / "spe9/audit").mkdir(exist_ok=False)
        julia(res, "build_spe9.jl")
    else:
        q = root / "norne"
        deck = root / "inputs/geoenergyio/NORNE_NOHYST.DATA"
        state = q / "state"
        state.mkdir(parents=True, exist_ok=False)
        julia(res, "export_grid.jl", deck, q / "static")
        subprocess.run(
            [
                os.environ["BHP_STATIC_PYTHON"],
                str(project / "src/static_upscaling.py"),
            ],
            env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
            check=True,
        )
        for name, digest in meta(project / "design/static_reference.json").items():
            check(q / "coarse" / name, digest)
        julia(res, "warmstart_history.jl", deck, state, 187)
        ready = state / "fine_checkpoint_ready.jls"
        julia(
            res,
            "restore_checkpoint.jl",
            state / "fine_checkpoint.jls",
            ready,
            state / "restore.txt",
        )
        julia(res, "coarse_assemble.jl", "checkpoint", q / "coarse", ready, q / "coarse")
    expected = meta(project / "design/snapshot_reference.json")[res]
    for label, key in expected.items():
        path = (
            root / "spe9/models" / f"{label}.jls"
            if res == "SPE9"
            else root
            / "norne"
            / (
                "state/fine_checkpoint_ready.jls"
                if label == "fine"
                else "coarse/coarse_checkpoint.jls"
            )
        )
        print(res, label, "serialized SHA-256 matches archive:", sha(path) == key)


def run(res, stage, selected):
    for file, digest in meta(project / "design/expected.json").items():
        check(root / "plans" / file, digest)
    if stage == "test-coarse":
        verify_models()
    if stage == "test-fine":
        verify_predictions()
    cases = (
        ids(res, "train") + ids(res, "validation") if stage == "development" else ids(res, "test")
    )
    if selected:
        if selected not in cases:
            raise ValueError("Case outside selected split")
        cases = [selected]
    grids = ["coarse", "fine"] if stage == "development" else [stage.split("-")[1]]
    for case in cases:
        for grid in grids:
            guard(case, grid)
            d = folder(case, grid)
            if (d / "done.json").is_file():
                rec = meta(d / "done.json")
                assert rec["case"] == case and rec["grid"] == grid
                for name, digest in rec["files"].items():
                    check(d / name, digest)
                continue
            julia(res, "spe.jl" if res == "SPE9" else "norne.jl", case, grid, sys.executable)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["build", "development", "test-coarse", "test-fine"])
    p.add_argument("reservoir", choices=reservoirs)
    p.add_argument("--case")
    a = p.parse_args()
    if a.stage == "build":
        build(a.reservoir)
    else:
        run(a.reservoir, a.stage, a.case)
