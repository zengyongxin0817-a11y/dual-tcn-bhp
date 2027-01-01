import hashlib, pandas as pd, numpy as np
from pathlib import Path


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return pd.read_csv(p, float_precision="round_trip")


from registry import folder, splits, plans

ids = list(splits.query("reservoir=='SPE9' ").index)
wells = ["INJE1"] + ["PRODU%d" % i for i in range(2, 27)]
root = Path(__file__).resolve().parent
base = root.parent
M = base / "work/spe9"
psi = 6894.757293168361
B = 86400 / 0.158987294928
rho = np.array([1009.4995802903419, 720.6001859556211, 1.127539636893054])
prod = wells[1:]


def check_case(case):
    assert case in ids
    dir = folder(case, "coarse")

    files = ["daily.csv", "accepted_steps.csv", "material_balance.csv"]
    hashes = {n: sha(dir / n) for n in files}

    raw = read(dir / "accepted_steps.csv")
    daily = read(dir / "daily.csv")
    mb = read(dir / "material_balance.csv")
    timing = read(dir / "timing.csv").iloc[0]
    n = int(timing.ministeps)
    assert n >= 900
    assert len(raw) == 26 * n and len(daily) == 23400 and len(mb) == 2700
    assert (
        not raw.duplicated(["time_day", "well"]).any()
        and not daily.duplicated(["day", "well"]).any()
    )
    assert not mb.duplicated(["day", "component"]).any()
    for tb in [raw, daily, mb]:
        assert not tb.isna().any().any() and np.isfinite(tb.select_dtypes("number")).all().all()
        assert set(tb.day) == set(range(1, 901))
    np.testing.assert_allclose(raw.groupby(["day", "well"]).dt_day.sum(), 1.0, rtol=0, atol=1e-10)
    sched = read(plans / "SPE9_schedules.csv")
    for e in sched[sched.case == case].itertuples():
        z = daily[(daily.well == e.well) & daily.day.between(e.first_day, e.last_day)]
        assert len(z) == e.last_day - e.first_day + 1 and z.target_stb_d.eq(e.target_stb_d).all()
        assert z.bhp_limit_psia.eq(1000).all() and z.bhp_psia.min() >= 998
    assert daily.query("well=='INJE1'").target_stb_d.eq(5000).all()
    assert set(raw.well) == set(daily.well) == set(wells)
    assert mb.relative_to_initial.abs().max() <= 0.001
    assert set(daily.query("well!='INJE1'").active_control) == {"bhp", "orat"}

    def well_field(df, field, key="time_day"):
        return df.pivot(index=key, columns="well", values=field)[prod].to_numpy()

    fields = [
        "bhp_psia",
        "oil_stb_d",
        "water_stb_d",
        "gas_mscf_d",
        "target_stb_d",
        "active_control",
    ]
    end = raw.groupby(["day", "well"], sort=False).tail(1)
    np.testing.assert_allclose(end.time_day, end.day, atol=1e-8, rtol=0)
    for field in fields:
        assert np.array_equal(well_field(end, field), well_field(daily, field, "day"))
    x = read(M / "audit/completions.csv")
    c = x.query("model=='coarse2' and well!='INJE1'").reset_index(drop=True)
    assert len(c) == 75 and list(c.well) == np.repeat(prod, 3).tolist()
    assert np.array_equal(c.k, np.tile([2, 3, 4], 25))
    z = np.fromfile(dir / "connections.f64", dtype="<f8").reshape(n, 25, 3, 50)
    assert np.isfinite(z).all()
    assert np.array_equal(z[:, 0, 0, 0], np.arange(1, n + 1))
    for i in [0, 1, 2]:
        assert (z[:, :, :, i] == z[:, 0, 0, i, None, None]).all()
    assert np.array_equal(z[:, 0, 0, 1], raw[raw.well == "PRODU2"].day)
    assert np.array_equal(z[:, 0, 0, 2] / 86400, raw[raw.well == "PRODU2"].dt_day)
    assert np.array_equal(z[0, :, :, 3], np.repeat(np.arange(2, 27)[:, None], 3, axis=1))
    for j, col in [
        (4, "completion"),
        (5, "assigned_cell"),
        (6, "used_wi_m3"),
        (7, "coarse_gravity_m2_s2"),
    ]:
        assert np.array_equal(
            z[:, :, :, j], np.broadcast_to(c[col].to_numpy().reshape(25, 3), (n, 25, 3))
        ), col
    assert np.array_equal(
        z[:, :, :, 6], np.broadcast_to(c.fine_wi_m3.to_numpy().reshape(25, 3), (n, 25, 3))
    )
    assert np.array_equal(z[:, :, :, 10], z[:, :, :, 46])
    assert (z[:, :, :, 8] > 0).all() and (z[:, :, :, 15:18] >= 0).all()
    assert (z[:, :, :, 18:24] > 0).all() and (z[:, :, :, 39:45] > 0).all()
    sat = 0
    for s in [z[:, :, :, 12:15], z[:, :, :, 36:39]]:
        assert (s >= -1e-8).all() and (s <= 1 + 1e-8).all()
        sat = max(sat, np.max(abs(s.sum(axis=3) - 1)))
    assert sat < 1e-8
    assert np.array_equal(
        z[:, 8, :, [5, 8, 12, 13, 14, 15, 16, 17]], z[:, 9, :, [5, 8, 12, 13, 14, 15, 16, 17]]
    )
    assert np.all(z[:, 8, :, 6] != z[:, 9, :, 6])
    assert np.max(abs(z[:, :, 0, 9] / psi - well_field(raw, "bhp_psia"))) < 1e-8
    for a1, b1 in [(9, 10), (24, 33), (36, 46), (47, 50)]:
        assert np.all(z[:, :, :, a1:b1] == z[:, :, 0:1, a1:b1])
    for i in range(1, n):
        assert np.array_equal(z[i, :, :, 47:50], z[i - 1, :, :, 24:27])
    assert (
        np.max(abs(z[:, :, :, 24:27] - z[:, :, :, 47:50] - z[:, :, :, 27:30] * z[:, :, :, 2:3]))
        < 1e-8
    )
    delta = z[:, :, :, 8] - z[:, :, :, 9] - z[:, :, :, 10]
    reverse = delta < 0
    wi = z[:, :, :, 6]
    mob = z[:, :, :, 15:18]
    eff = np.where(reverse[..., None], mob.sum(axis=3)[..., None] * z[:, :, :, 36:39], mob)
    shrink = np.where(reverse[..., None], z[:, :, :, 39:42], z[:, :, :, 18:21])
    dens = np.where(reverse[..., None], z[:, :, :, 42:45], z[:, :, :, 21:24])
    rs = np.where(reverse, z[:, :, :, 45], z[:, :, :, 11])
    rate = (wi * delta)[..., None] * eff
    oil = rate[:, :, :, 1] * shrink[:, :, :, 1]
    flux = np.stack(
        [
            rate[:, :, :, 0] * dens[:, :, :, 0],
            oil * rho[1],
            (rate[:, :, :, 2] * shrink[:, :, :, 2] + oil * rs) * rho[2],
        ],
        axis=3,
    )
    fluxdiff = np.max(abs(flux - z[:, :, :, 33:36]))
    assert fluxdiff < 1e-10
    g = wi * eff[:, :, :, 1] * shrink[:, :, :, 1] * B * psi
    q = z[:, :, :, 34] * B / rho[1]
    assert np.max(abs(g * delta / psi - q)) < 1e-8
    assert np.all(g >= 0) and np.all(q[reverse] <= 0) and np.all(q[delta > 0] >= 0)
    assert np.all(np.isfinite(g))
    dt = z[:, 0, 0, 2] / 86400
    day = z[:, 0, 0, 1].astype(int)
    last = np.where(np.r_[np.diff(day) != 0, True])[0]
    assert np.array_equal(day[last], np.arange(1, 901))
    scale = np.array([B, B, 86400 / (0.028316846592 * 1000)]) / rho
    surface = z[:, :, 0, 30:33]
    storage = z[:, :, 0, 27:30]
    native_rate = -np.stack(
        [well_field(raw, k) for k in ["water_stb_d", "oil_stb_d", "gas_mscf_d"]], axis=2
    )
    surf_diff = np.max(abs(-surface * scale - native_rate))
    total_mass_error = np.max(abs((native_rate / scale + surface).sum(2)))
    assert total_mass_error < 1e-10
    disagreement = np.max(abs(-surface * scale - native_rate), axis=2) > 1e-7
    if disagreement.any():
        rows = []
        for i, j in np.argwhere(disagreement):
            rows.append(
                dict(
                    case=case,
                    day=int(day[i]),
                    step=int(i + 1),
                    well=prod[j],
                    report_water=native_rate[i, j, 0],
                    report_oil=native_rate[i, j, 1],
                    report_gas=native_rate[i, j, 2],
                    component_water=-surface[i, j, 0] * scale[0],
                    component_oil=-surface[i, j, 1] * scale[1],
                    component_gas=-surface[i, j, 2] * scale[2],
                    total_kg_s_error=(native_rate[i, j] / scale + surface[i, j]).sum(),
                )
            )
        pd.DataFrame(rows).to_csv(dir / "surface_disagreement.csv", index=False)
        print(
            "Native phase vs component rate discrepancies",
            case,
            len(rows),
            "max total mass error",
            total_mass_error,
            flush=True,
        )
    err = (z[:, :, :, 33:36].sum(2) - storage + surface) * scale

    def integrate(v):
        out = np.zeros((900,) + v.shape[1:])
        np.add.at(out, day - 1, v * dt.reshape((-1,) + (1,) * (v.ndim - 1)))
        return out

    vol = integrate(q)
    dayvol = -np.stack(
        [well_field(daily, k, "day") for k in ["water_stb", "oil_stb", "gas_mscf"]], axis=2
    )
    assert np.max(abs(integrate(native_rate) - dayvol)) < 1e-7
    storage_day = integrate(storage * scale)
    dayerr = np.abs(integrate(z[:, :, :, 33:36].sum(2) * scale) - storage_day - dayvol)
    component_day = integrate(-surface * scale)
    assert np.max(abs(dayerr - np.abs(integrate(err) + component_day - dayvol))) < 1e-7
    assert (
        np.max(abs((component_day - dayvol) / scale).sum(axis=2)) < 1e-7
        if not disagreement.any()
        else np.max(abs(((component_day - dayvol) / scale).sum(axis=2))) < 1e-7
    )
    daystock = z[last, :, 0, 24:27]
    stock_delta = daystock - np.concatenate([z[0:1, :, 0, 47:50], daystock[:-1]])
    assert np.max(abs(stock_delta * scale / 86400 - storage_day)) < 1e-7
    assert np.allclose(
        vol.sum(2) - storage_day[:, :, 1] - dayvol[:, :, 1],
        (integrate(err) + component_day - dayvol)[:, :, 1],
        atol=1e-7,
        rtol=0,
    )
    info = {
        "case": case,
        "day": np.repeat(np.arange(1, 901), 75),
        "well": np.tile(c.well, 900),
        "completion": np.tile(c.completion, 900),
        "layer_k": np.tile(c.k, 900),
        "fine_cell": np.tile(c.fine_cell, 900),
        "coarse_cell": np.tile(c.assigned_cell, 900),
        "n_substeps": np.repeat(np.bincount(day)[1:], 75),
    }
    cols = [
        "step",
        "day",
        "dt_s",
        "well_no",
        "completion",
        "coarse_cell",
        "WI_m3",
        "gravity_m2_s2",
        "reservoir_P_Pa",
        "BHP_Pa",
        "connection_drop_Pa",
        "Rs",
        "Sw",
        "So",
        "Sg",
        "lambda_w",
        "lambda_o",
        "lambda_g",
        "b_w",
        "b_o",
        "b_g",
        "rho_w",
        "rho_o",
        "rho_g",
        "mass_w",
        "mass_o",
        "mass_g",
        "dm_w",
        "dm_o",
        "dm_g",
        "surface_w",
        "surface_o",
        "surface_g",
        "conn_w",
        "conn_o",
        "conn_g",
        "well_Sw",
        "well_So",
        "well_Sg",
        "well_bw",
        "well_bo",
        "well_bg",
        "well_rhow",
        "well_rhoo",
        "well_rhog",
        "well_Rs",
        "lagged_drop_Pa",
        "prev_mass_w",
        "prev_mass_o",
        "prev_mass_g",
    ]
    assert len(cols) == 50
    for i in [6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 33, 34, 35]:
        info[cols[i]] = z[last, :, :, i].ravel()
    info.update(
        reservoir_P_psia=z[last, :, :, 8].ravel() / psi,
        BHP_psia=z[last, :, :, 9].ravel() / psi,
        effective_dp_psi=delta[last].ravel() / psi,
        oil_STBd=q[last].ravel(),
        oil_STB_day=vol.ravel(),
        G_STBd_psi=g[last].ravel(),
        G_forward_STBd_psi=(wi * mob[:, :, :, 1] * z[:, :, :, 19] * B * psi)[last].ravel(),
        G_reverse_STBd_psi=(wi * mob.sum(3) * z[:, :, :, 37] * z[:, :, :, 40] * B * psi)[
            last
        ].ravel(),
        flow_direction=np.sign(delta[last]).astype(int).ravel(),
        reverse_duration_day=integrate(reverse.astype(float)).ravel(),
    )
    df = pd.DataFrame(info)
    assert len(df) == 67500 and not df.duplicated(["day", "well", "completion"]).any()
    assert not df.isna().any().any() and np.isfinite(df.select_dtypes("number")).all().all()
    assert np.array_equal(df.groupby(["day", "well"]).size().to_numpy(), np.full(22500, 3))
    if not (dir / "layer_daily.csv.gz").exists():
        df.to_csv(dir / "layer_daily.csv.gz", index=False, compression="gzip")
    y = read(dir / "layer_daily.csv.gz")
    pd.testing.assert_frame_equal(y, df, check_exact=True, check_dtype=False)
    assert all(np.issubdtype(y[col].dtype, np.integer) for col in ["day", "flow_direction"])
    mass_table = pd.DataFrame(
        {
            "case": case,
            "day": np.repeat(np.arange(1, 901), 25),
            "well": np.tile(prod, 900),
            "well_storage_oil_kg": daystock[:, :, 1].ravel(),
            "well_storage_change_oil_kg": stock_delta[:, :, 1].ravel(),
            "well_storage_change_oil_STB": storage_day[:, :, 1].ravel(),
            "oil_surface_STB": dayvol[:, :, 1].ravel(),
            "sum_connections_oil_STB": vol.sum(2).ravel(),
            "oil_closure_signed_STB": (integrate(err) + component_day - dayvol)[:, :, 1].ravel(),
            "water_closure_signed_STB": (integrate(err) + component_day - dayvol)[:, :, 0].ravel(),
            "gas_closure_signed_MSCF": (integrate(err) + component_day - dayvol)[:, :, 2].ravel(),
        }
    )
    mass_table.to_csv(dir / "well_storage_daily.csv.gz", index=False, compression="gzip")
    t = dict(
        方案=case,
        报告天数=900,
        接受步数=n,
        拆步日=";".join(map(str, np.where(np.bincount(day) > 1)[0])),
        生产井数=25,
        完井数=75,
        完井日数=len(df),
        接受步连接记录=n * 75,
        井级日报一致="日末校验",
        接受步一致="日内校验",
        物质平衡一致="阈值校验",
        缺失字段数=0,
        重复键数=0,
        反向完井日=int(reverse[last].sum()),
        反向接受步连接数=int(reverse.sum()),
        反向井日=int(reverse[last].any(2).sum()),
        反向累计连接日=float(integrate(reverse.astype(float)).sum()),
        零压差完井日=int((delta[last] == 0).sum()),
        反向油通量为零数=int((reverse & (q == 0)).sum()),
        正向油通量为零数=int(((delta > 0) & (q == 0)).sum()),
        饱和度和最大偏差=sat,
        连接压差回放最大绝差_Pa=float(abs(z[:, :, :, 10] - z[:, :, :, 46]).max()),
        WI最大绝差_m3=float(np.max(abs(wi - c.used_wi_m3.to_numpy().reshape(25, 3)))),
        分层通量复算最大绝差_kg每s=fluxdiff,
        井口相率换算最大绝差=float(surf_diff),
        井口总质量流率最大绝差_kg每s=total_mass_error,
        相率差异接受步数=int(disagreement.sum()),
        井储量变化最大绝差_kg=float(abs(stock_delta - storage_day * 86400 / scale).max()),
        井级水量闭合最大绝差_STB=dayerr[:, :, 0].max(),
        井级油量闭合平均绝差_STB=dayerr[:, :, 1].mean(),
        井级油量闭合最大绝差_STB=dayerr[:, :, 1].max(),
        井级油量闭合绝差超1STB井日数=int((dayerr[:, :, 1] > 1).sum()),
        井级气量闭合最大绝差_MSCF=dayerr[:, :, 2].max(),
        全场物质平衡最大相对偏差=mb.relative_to_initial.abs().max(),
        最小导流能力_STB每d每psi=g.min(),
        最大导流能力_STB每d每psi=g.max(),
        求解耗时_s=timing.solve_s,
        日报SHA256=hashes["daily.csv"],
        接受步SHA256=hashes["accepted_steps.csv"],
        物质平衡SHA256=hashes["material_balance.csv"],
        本地分层日报SHA256=sha(dir / "layer_daily.csv.gz"),
        本地接受步数组SHA256=sha(dir / "connections.f64"),
        本地井储量SHA256=sha(dir / "well_storage_daily.csv.gz"),
    )
    pd.DataFrame([t]).to_csv(dir / "qc.csv", index=False, encoding="utf-8-sig")
    print(
        "QC",
        case,
        "records",
        len(df),
        "reverse",
        t["反向完井日"],
        "oil closure mean/max",
        t["井级油量闭合平均绝差_STB"],
        t["井级油量闭合最大绝差_STB"],
        flush=True,
    )
