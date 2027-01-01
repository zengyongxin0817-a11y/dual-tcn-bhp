"""Regenerate the main paper figures from the results in work/."""

from pathlib import Path
import os, sys, subprocess, argparse
import numpy as np
import pandas as pd
from shutil import copyfile

project = Path(__file__).resolve().parents[1]
work = project / "work"
folder = work / "figures"


def run(name, *args):
    subprocess.run(
        [sys.executable, "-B", str(project / "figures" / f"{name}.py"), *map(str, args)], check=True
    )


def architecture_data():
    sys.path.insert(0, str(project / "src"))
    from features import raw, normalize
    from registry import meta

    x, w, p, co = raw("Y01")
    info = meta(work / "models/SPE9/128/inputs.json")
    z = normalize(x, w, np.array(info["mu"]), np.array(info["std"]))[0, 299:330]
    seq = (z * w[0].astype("float32")[None, :, None]).sum(1)
    np.savez_compressed(
        folder / "SPE9_Y01_PRODU2.npz", sequence=seq, layers=z[:, :, :9], well=z[:, 0, 9:], wi=w[0]
    )


def tables():
    for k in range(1, 8):
        (folder / f"chapter03_{k}").mkdir(parents=True, exist_ok=True)
    for n in (2, 3):
        run("extract" + str(n))
        if n == 2:
            run("compact")
        run("summary" + str(n))
    df = pd.read_csv(work / "scores.csv", float_precision="round_trip")
    main = df.query('well=="ALL"').copy()
    main["split"] = "test"
    main["step"] = np.where(main.budget == 0, "coarse", "final")
    val = pd.read_csv(work / "validation.csv", float_precision="round_trip")
    val["split"] = "validation"
    data = pd.concat([main, val], ignore_index=True)
    data["updates"] = np.where(data.step == "600", 600, 75 * data.budget)
    data.to_csv(folder / "chapter03_4/case_mae.csv", index=False)
    run("summary4")
    a = pd.read_csv(work / "comparison_scores.csv", float_precision="round_trip")
    a.query('group=="test" and well=="ALL"').to_csv(folder / "chapter03_5/cases.csv", index=False)
    p = pd.read_csv(work / "comparison_pairs.csv", float_precision="round_trip")
    p.query(
        'well=="ALL" and seed=="mean" and metric in ["orat_mae","main_miss_pct","main_false_pct","main_mismatch_pct"]'
    ).to_csv(folder / "chapter03_5/paired.csv", index=False)
    run("summary5")
    timing = pd.read_csv(work / "timing.csv", float_precision="round_trip")
    timing = timing[timing.budget == timing.reservoir.map({"SPE9": 128, "Norne": 64})]
    timing.to_csv(folder / "chapter03_6/timings.csv", index=False)
    for f in ("fit.csv", "training_simulation.csv"):
        copyfile(work / f, folder / "chapter03_6" / f)
    run("summary6")
    main = main[
        (main.budget == 0) | (main.budget == main.reservoir.map({"SPE9": 128, "Norne": 64}))
    ]
    main[
        [
            "reservoir",
            "case",
            "seed",
            "n",
            "n_orat",
            "n_bhp",
            "n_lrat",
            "main_pred_bhp",
            "main_miss",
            "main_false",
        ]
    ].to_csv(folder / "chapter03_7/mode_counts.csv", index=False)
    run("summary7")


def draw():
    if not os.environ.get("BHP_FONT_DIR"):
        raise SystemExit("Set BHP_FONT_DIR to your licensed Times New Roman font directory.")
    run("architecture")
    run("reservoir")
    run("results", *range(5, 16))
    assert len(list(folder.glob("Fig*.pdf"))) == 15


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "draw", "all"])
    args = parser.parse_args()
    if args.stage != "draw":
        sys.path.insert(0, str(project / "src"))
        from pipeline import verify_predictions

        verify_predictions()
        folder.mkdir(exist_ok=True)
        run("grid_inputs")
        architecture_data()
        tables()
    if args.stage != "prepare":
        draw()
