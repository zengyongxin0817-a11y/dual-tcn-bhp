import numpy as np
import pandas as pd
from registry import checkplan, days, folder, read, splits, wells


def raw(case):
    r = splits.loc[case, "reservoir"]
    c = checkplan(case, "coarse")
    z = read(folder(case, "coarse") / "layer_daily.csv.gz")
    n, t = len(wells[r]), days[r]
    assert not z.duplicated(["well", "day", "completion"]).any()
    assert not z.isna().any().any()
    if r == "SPE9":
        order = pd.MultiIndex.from_product([wells[r], range(1, t + 1), [1, 2, 3]])
        z = z.set_index(["well", "day", "completion"]).loc[order]
        assert (z.layer_k.values == np.tile([2, 3, 4], n * t)).all()
        assert np.allclose(z.BHP_psia, np.repeat(c.bhp_psia, 3), rtol=0, atol=1e-8)
        assert np.array_equal(z.oil_STBd < 0, z.flow_direction < 0)
        assert (z.G_STBd_psi > 0).all()
        feat = (
            z[
                [
                    "reservoir_P_psia",
                    "effective_dp_psi",
                    "Sw",
                    "So",
                    "Sg",
                    "lambda_o",
                    "WI_m3",
                    "G_STBd_psi",
                    "oil_STBd",
                ]
            ]
            .to_numpy()
            .reshape(n, t, 3, 9)
        )
        state = np.column_stack(
            [
                c.bhp_psia,
                c.target_stb_d,
                -c.oil_stb_d,
                -c.water_stb_d,
                -c.gas_mscf_d,
                c.active_control.eq("orat"),
                feat[:, :, :, 7].sum(2).ravel(),
            ]
        ).reshape(n, t, 7)
        x = np.concatenate([feat, np.broadcast_to(state[:, :, None, :], (n, t, 3, 7))], axis=-1)
        wi = feat[:, :, :, 6]
        assert np.array_equal(wi, np.broadcast_to(wi[:, 0:1, :], wi.shape))
        w = wi[:, 0, :] / wi[:, 0, :].sum(1, keepdims=True)
        mode = c.active_control
    else:
        assert (z.dp_Pa != 0).all()
        z["effective_wi"] = z["mask"] * z.WI_m3
        z["total_g"] = z.oil_sm3d / (z.dp_Pa / 1e5)
        assert (z.total_g >= 0).all()
        np.testing.assert_allclose(
            z.total_g, z.G_sm3d_bar + z.gas_oil_sm3d / (z.dp_Pa / 1e5), rtol=1e-12, atol=1e-9
        )
        z["grid_bara"] = z.grid_P_Pa / 1e5
        z["dp_bar"] = z.dp_Pa / 1e5
        x = np.zeros((n, t, 9, 16), dtype=np.float64)
        w = np.zeros((n, 9))
        for i, well in enumerate(wells[r]):
            layer = z[z.well == well].sort_values(["day", "completion"])
            m = len(layer) // t
            active = layer["mask"].to_numpy().reshape(t, m)
            assert (active == active[0]).all()
            feat = (
                layer[
                    [
                        "grid_bara",
                        "dp_bar",
                        "Sw",
                        "So",
                        "Sg",
                        "lambda_o",
                        "effective_wi",
                        "total_g",
                        "oil_sm3d",
                    ]
                ]
                .to_numpy()
                .reshape(t, m, 9)[:, active[0].astype(bool), :]
            )
            k = feat.shape[1]
            assert k == [8, 2, 9, 9][i] and (feat[:, :, 6] > 0).all()
            assert np.all(feat[:, :, 6] == feat[0, :, 6])
            w[i, :k] = feat[0, :, 6] / feat[0, :, 6].sum()
            wellinfo = c.loc[well]
            np.testing.assert_allclose(
                layer.BHP_Pa.to_numpy().reshape(t, m) / 1e5,
                np.broadcast_to(wellinfo.bhp_bara.to_numpy()[:, None], (t, m)),
                atol=1e-10,
                rtol=0,
            )
            state = np.column_stack(
                [
                    wellinfo.bhp_bara,
                    wellinfo.plan_orat_sm3_day,
                    wellinfo.oil_sm3d_production_positive,
                    wellinfo.water_sm3d_production_positive,
                    wellinfo.gas_sm3d_production_positive,
                    wellinfo.actual_control.eq("orat"),
                    feat[:, :, 7].sum(1),
                ]
            )
            x[i, :, :k, :] = np.concatenate(
                [feat, np.broadcast_to(state[:, None, :], (t, k, 7))], axis=-1
            )
        mode = c.actual_control
    assert np.isfinite(x).all() and np.allclose(w.sum(1), 1.0, rtol=0, atol=1e-14)
    p = x[:, :, 0, 9].copy()
    co = mode.to_numpy().reshape(n, t).astype("U16")
    assert np.array_equal(x[:, :, 0, 14].astype(bool), co == "orat")
    return x, w, p, co


def labels(case):
    r = splits.loc[case, "reservoir"]
    f = checkplan(case, "fine")
    p, m = ("bhp_psia", "active_control") if r == "SPE9" else ("bhp_bara", "actual_control")
    return f[p].to_numpy().reshape(-1, days[r]), f[m].to_numpy().reshape(-1, days[r]).astype("U16")


def rows(x, w):
    if w.shape[1] == 3:
        return x.reshape(-1, 16)
    return np.concatenate([a[:, : np.count_nonzero(b)].reshape(-1, 16) for a, b in zip(x, w)])


def normalize(x, w, mu, std):
    out = ((x - mu) / std).astype("float32")
    for i, weight in enumerate(w):
        out[i, :, weight == 0, :] = 0
    assert np.isfinite(out).all()
    return out
