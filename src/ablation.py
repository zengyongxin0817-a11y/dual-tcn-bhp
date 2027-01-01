import numpy as np
from registry import check, days, ids, meta, root, scale, stamp, wells

bud = {"SPE9": 128, "Norne": 64}
import torch
from torch import nn
from networks import network, tensors
from features import normalize
from prepare import stats as scale_stats


def make_net(method):
    if method == "B":
        blocks = []
        for n in [16, 29, 29, 29]:
            blocks.extend([nn.Linear(n, 29), nn.ReLU()])
        model = nn.Sequential(*blocks, nn.Linear(29, 1))
    elif method == "C":
        model = network.TCN()
        model.layers[0] = nn.Conv1d(7, 16, 3, dilation=1)
    else:
        raise ValueError(method)
    assert sum(p.numel() for p in model.parameters()) == {"B": 3133, "C": 2721}[method]
    return model


def forward(method, model, x):
    if method == "B":
        return model(x).squeeze(-1)
    weight = torch.ones((*x.shape[:2], 1), dtype=x.dtype)
    return model(x[:, :, None, :], weight, "C")


def scaler(r):
    info = meta(root / "models" / r / str(bud[r]) / "inputs.json")
    return np.array(info["mu"]), np.array(info["std"])


def pool(x, w, r):
    a, weights = tensors(normalize(x, w, *scaler(r)), w)
    wh = a[:, :, 0, 9:].clone()
    for k in range(1, w.shape[1]):
        live = w[:, k] > 0
        assert torch.equal(wh[live], a[live, :, k, 9:])
    pooled = (a * weights[..., None]).sum(2)
    torch.testing.assert_close(pooled[:, :, 9:], wh, rtol=1e-6, atol=1e-6)
    assert torch.isfinite(pooled).all() and torch.isfinite(wh).all()
    return pooled, wh


def ablation_inputs(r):
    b = bud[r]
    directory = root / "models" / r / str(b)
    info = meta(directory / "inputs.json")
    for m, n in zip(scaler(r), scale_stats(r, b)):
        np.testing.assert_array_equal(m, n)
    output = []
    counts = []
    for case in ids(r, "train"):
        path = root / "cache" / f"{case}.npz"
        check(path.with_suffix(".json"), info["sources"][case])
        check(path, meta(path.with_suffix(".json"))["file"])
        with np.load(path) as d:
            x, w, co, truth, p, y, mask = [
                d[k] for k in ["x", "w", "co", "truth", "p", "y", "mask"]
            ]
            assert np.array_equal(x[:, :, 0, 9], p)
            assert np.array_equal(
                mask, np.isin(co, ["bhp", "orat"]) & np.isin(truth, ["bhp", "orat"])
            )
            if r == "SPE9":
                assert mask.all()
            assert np.isfinite(y).all()
            target = torch.from_numpy(((y - p) / scale[r]).astype("float32"))
            output.append((*pool(x, w, r), target, torch.from_numpy(mask)))
            counts.append(
                [int((truth == "orat").sum()), int((truth == "bhp").sum()), int(mask.sum())]
            )
    a, wh, y, mask = map(torch.cat, zip(*output))
    assert a.shape == (len(wells[r]) * b, days[r], 16)
    assert wh.shape == (*a.shape[:2], 7)
    assert int(mask.sum()) == sum(q["eligible"] for q in info["coverage"])
    train = dict(B=a, C=wh)
    print(
        stamp(),
        r,
        "input sizes",
        a.shape,
        wh.shape,
        "ORAT/BHP/eligible",
        np.sum(counts, axis=0),
        flush=True,
    )
    return train, y, mask
