import numpy as np
import sys
import tomli as tomllib
from registry import checkplan, fileset, folder, guard, read, save, sha, splits, wells


def qc(case, grid):
    res = splits.loc[case, "reservoir"]
    guard(case, grid)

    d = folder(case, grid)
    assert not (d / "done.json").exists()
    x = checkplan(case, grid)
    steps = read(d / "accepted_steps.csv")
    balance = read(d / "material_balance.csv")
    if res == "SPE9":
        timing = read(d / "timing.csv").iloc[0]
        assert timing.ministeps >= 900 and timing.newtons > 0 and timing.linear_iterations > 0
        assert steps.loc[steps.well != "INJE1", "bhp_psia"].min() >= 998
        assert steps.loc[steps.well == "INJE1", "bhp_psia"].max() <= 4002
        assert steps.well.nunique() == 26 and len(steps) == 26 * timing.ministeps
        assert not steps.duplicated(["well", "time_day"]).any()
        np.testing.assert_allclose(
            steps.groupby(["well", "day"]).dt_day.sum(), 1, atol=1e-10, rtol=0
        )
        assert len(balance) == 2700 and not balance.duplicated(["day", "component"]).any()
        assert balance.relative_to_initial.abs().max() <= 0.001
        assert x.active_control.isin(["bhp", "orat"]).all()
        assert (x.oil_stb_d <= 1e-6).all()
        rates = steps[steps.well != "INJE1"]
        excess = -rates.oil_stb_d - rates.target_stb_d
        assert np.isfinite(excess).all()
        print(
            "Native rate excess STB/d",
            case,
            grid,
            "count above 1e-4",
            int((excess > 1e-4).sum()),
            "maximum",
            float(excess.max()),
            flush=True,
        )
        end = steps.groupby(["well", "day"]).tail(1).set_index(["well", "day"]).loc[x.index]
        for col in [
            "active_control",
            "bhp_psia",
            "target_stb_d",
            "oil_stb_d",
            "water_stb_d",
            "gas_mscf_d",
        ]:
            np.testing.assert_array_equal(x[col], end[col])
        if grid == "coarse":
            import speqc

            speqc.check_case(case)
    else:
        sm = tomllib.loads((d / "summary.toml").read_text())
        assert (
            sm["completed"]
            and sm["completed_days"] == 180
            and sm["max_relative_mass_closure"] < 1e-5
        )
        assert sm["reports"] == 180 and sm["newtons"] > 0 and sm["linear_iterations"] > 0
        assert steps.well.nunique() == 36 and len(steps) == 36 * sm["accepted_steps"]
        assert not steps.duplicated(["well", "day"]).any()
        assert (
            len(balance) == sm["accepted_steps"] * 3 and balance.relative_closure.abs().max() < 1e-5
        )
        np.testing.assert_allclose(steps.groupby("well").dt_day.sum(), 180, atol=1e-8, rtol=0)
        live = steps[steps.well.isin(wells[res]) & steps.actual_control.ne("disabled")]
        assert np.isfinite(live.bhp_bara).all() and live.pressure_floor_bara.eq(60).all()
        assert (live.pressure_floor_bara - live.bhp_bara <= 0.01).all()
        assert (live.oil_sm3d_production_positive - live.plan_orat_sm3_day <= 1).all()
        plan = read(d / "target_assembly.csv")
        assert set(plan.well) == set(wells[res]) and set(plan.stage) == {1, 2, 3}
        assert (
            plan.bhp_floor_bara.eq(60).all()
            and (plan.gas_limit_sm3d <= 4e6).all()
            and (plan.liquid_limit_sm3d <= 8000).all()
        )
        assert plan.new_target_type.eq("SurfaceOilRateTarget").all()
        assert x.actual_control.isin(
            ["bhp", "orat", "lrat", "grat", "disabled", "rate", "wrat", "resv"]
        ).all()
        end = steps[
            steps.well.isin(wells[res])
            & np.isclose(steps.day, steps.day.round(), rtol=0, atol=1e-8)
        ].copy()
        end.day = end.day.round().astype(int)
        end = end.set_index(["well", "day"], verify_integrity=True).loc[x.index]
        for col in [
            "actual_control",
            "bhp_bara",
            "plan_orat_sm3_day",
            "oil_sm3d_production_positive",
            "water_sm3d_production_positive",
            "gas_sm3d_production_positive",
        ]:
            np.testing.assert_array_equal(x[col], end[col])
        if grid == "coarse":
            import nqc

            nqc.validate(case)
    if grid == "fine" and (folder(case, "coarse") / "done.json").is_file():
        coarse = checkplan(case, "coarse")
        col = "target_stb_d" if res == "SPE9" else "plan_orat_sm3_day"
        np.testing.assert_array_equal(coarse[col], x[col])
        if res == "Norne":
            assert sha(d / "target_assembly.csv") == sha(
                folder(case, "coarse") / "target_assembly.csv"
            )
    files = fileset(case, grid)
    if res == "Norne":
        files += ["extra.csv", "wall.txt"]
    info = dict(case=case, grid=grid, files={f: sha(d / f) for f in files})
    save(d / "done.json", info)
    print("QC OK", case, grid, flush=True)


if __name__ == "__main__":
    qc(*sys.argv[1:])
