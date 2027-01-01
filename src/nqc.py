import numpy as np
import pandas as pd
import json
import tomli as tomllib
from registry import folder, qualified, read, sha, wells

wells = wells["Norne"]
q = qualified


def validate(name):
    d = folder(name, "coarse")
    summary = tomllib.loads((d / "summary.toml").read_text())
    assert (
        summary["completed_days"] == 180
        and summary["completed"]
        and summary["max_relative_mass_closure"] < 1e-5
    )
    z = read(d / "connections.csv")
    steps = summary["accepted_steps"]
    assert len(z) == steps * 40 and not z.duplicated(["step", "well", "completion"]).any()
    assert np.isfinite(z.select_dtypes("number")).all().all()
    assert z.groupby("step").size().eq(40).all()
    assert z.step.min() == 1 and z.step.max() == steps
    assert z.grid_P_Pa.gt(0).all() and z.BHP_Pa.gt(0).all()
    assert (
        z[["Sw", "So", "Sg"]].min().min() >= -1e-8 and z[["Sw", "So", "Sg"]].max().max() <= 1 + 1e-8
    )
    sat = (z[["Sw", "So", "Sg"]].sum(axis=1) - 1).abs().max()
    assert sat < 1e-8
    assert z[["lambda_w", "lambda_o", "lambda_g", "G_sm3d_bar"]].min().min() >= 0
    assert z[["b_g", "b_o", "well_bg", "well_bo", "WI_m3", "rhoOil"]].min().min() > 0
    dp = z.grid_P_Pa - z.BHP_Pa - z.H_Pa
    assert np.allclose(dp, z.dp_Pa, rtol=0, atol=1e-8)
    wi = read(q / "coarse/completion_mapping.csv").set_index(["well", "completion"])
    ref = wi.loc[pd.MultiIndex.from_frame(z[["well", "completion"]])]
    np.testing.assert_array_equal(z.WI_m3, ref.retained_wi_m3)
    np.testing.assert_array_equal(z.cell, ref.coarse_cell)
    assert z["mask"].between(0, 1).all()
    rev = dp < 0
    mob = z[["lambda_o", "lambda_w", "lambda_g"]].sum(axis=1)
    coeff = (
        np.where(rev, mob * z.well_So * z.well_bo, z.lambda_o * z.b_o)
        * z.WI_m3
        * z["mask"]
        * 86400
        * 1e5
    )
    gas = (
        np.where(rev, mob * z.well_Sg * z.well_bg * z.well_Rv, z.lambda_g * z.b_g * z.Rv)
        * z.WI_m3
        * z["mask"]
        * 86400
        * dp
    )
    gerr = abs(z.G_sm3d_bar - coeff).max()
    assert gerr < 1e-8
    qerr = abs(z.oil_sm3d - (coeff * dp / 1e5 + gas)).max()
    assert qerr < 1e-8
    assert np.max(abs(z.oil_kg_s * 86400 / z.rhoOil - z.oil_sm3d)) < 1e-8
    assert (z.oil_sm3d[rev] <= 0).all() and (z.oil_sm3d[~rev] >= 0).all()
    assert (z["mask"].eq(0) == False).all() or (z[z["mask"] == 0].oil_sm3d == 0).all()
    arr = z.groupby(["well", "step"], sort=False)
    wc = arr.first()
    timeline = read(d / "accepted_steps.csv").query("well in @wells").copy()
    timeline["step"] = timeline.groupby("well").cumcount() + 1
    step = timeline.set_index(["well", "step"]).loc[wc.index]
    assert np.max(abs(wc.day - step.day)) < 1e-8
    assert np.max(abs(wc.BHP_Pa / 1e5 - step.bhp_bara)) < 1e-8
    assert np.max(abs(wc.dt_s / 86400 - step.dt_day)) < 1e-8
    surf = -wc.surface_oil_kg_s * 86400 / wc.rhoOil
    assert np.max(abs(surf - step.oil_sm3d_production_positive)) < 1e-7
    oilerr = (arr.oil_kg_s.sum() + wc.surface_oil_kg_s) * wc.dt_s - (wc.well_oil_kg - wc.old_oil_kg)
    closure = oilerr / wc.rhoOil
    days = z[np.isclose(z.day, z.day.round(), atol=1e-8, rtol=0)].copy()
    days.day = days.day.round().astype(int)
    assert len(days) == 7200 and not days.duplicated(["well", "completion", "day"]).any()
    assert days.groupby(["well", "day"]).size().unstack().T.shape == (180, 4)
    assert (days.groupby(["well", "day"]).size().unstack().T == [8, 14, 9, 9]).all().all()
    assert not days.isna().any().any()
    days.to_csv(d / "layer_daily.csv.gz", index=False, compression="gzip")
    info = dict(
        case=name,
        days=180,
        wells=4,
        connections=40,
        records=len(days),
        steps=steps,
        reverse=int((days.oil_sm3d < 0).sum()),
        masked=int((days["mask"] != 1).sum()),
        vapoil=int((days.gas_oil_sm3d != 0).sum()),
        sat_err=sat,
        wi_err=0.0,
        g_err=gerr,
        q_err=qerr,
        closure_abs_mean_sm3=float(closure.abs().mean()),
        closure_abs_max_sm3=float(closure.abs().max()),
        mass_rel=summary["max_relative_mass_closure"],
        solver_s=summary["solve_wall_seconds"],
        setup_s=summary["setup_wall_seconds"],
        run_s=float((d / "wall.txt").read_text()),
        daily_sha=sha(d / "layer_daily.csv.gz"),
        raw_sha=sha(d / "connections.csv"),
    )
    print(info, flush=True)
    (d / "qc.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
