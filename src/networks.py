import numpy as np
from registry import budgets, floors, root, scale, seeds, wells

import torch
import network

assert torch.__version__ == "2.11.0+cpu" and np.__version__ == "2.2.6"
heads = ["residual", "classifier"]


def path(r, b, s, head, step="final"):
    return root / "models" / r / str(b) / f"{head}_{s}_{step}.pt"


def model(p):
    net = network.TCN().eval()
    net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    assert sum(t.numel() for t in net.parameters()) == 3153
    return net


def tensors(x, w):
    return torch.from_numpy(x), torch.from_numpy(w.astype("float32"))[:, None, :].expand(
        -1, x.shape[1], -1
    )


def predict(r, nets, x, w, p, co):
    with torch.inference_mode():
        a, b = tensors(x, w)
        ds, ls = [
            torch.cat([net(a[t], b[t], "C") for t in torch.arange(len(a)).split(10)])
            for net in nets
        ]
        prob = torch.sigmoid(ls).numpy()
        raw = p + ds.numpy().astype("float64") * scale[r]
        clipped = np.maximum(floors[r], raw)
        active = np.isin(co, ["orat", "bhp"])
        mode = np.where(active, np.where(prob >= 0.5, "bhp", "orat"), co).astype("U16")
        output = np.where(active, np.where(prob >= 0.5, floors[r], clipped), p)
        assert np.isfinite(output).all() and np.isfinite(prob).all()
        assert np.array_equal(output[~active], p[~active]) and np.array_equal(
            mode[~active], co[~active]
        )
        return dict(
            p=output,
            mode=mode,
            prob=np.where(active, prob, np.nan),
            j=clipped,
            raw=raw,
            logits=ls.numpy(),
            delta=ds.numpy().astype("float64") * scale[r],
        )


def batches(r, b, s):
    config = budgets.query("reservoir==@r and budget==@b").iloc[0]
    n = int(config.trajectories)
    assert n == len(wells[r]) * b and config.rounds == 30 and config.batch_size == 10
    assert [config.seed_1, config.seed_2, config.seed_3] == seeds
    gen = torch.Generator().manual_seed(s)
    order = []
    for epoch in range(30):
        if r == "SPE9":
            idx = torch.randperm(n, generator=gen)
        else:
            idx = torch.cat([torch.randperm(n, generator=gen) for j in range(7)])[: 25 * b]
        assert len(idx) == config.samples_per_round
        assert set(torch.bincount(idx).tolist()) == ({1} if r == "SPE9" else {6, 7})
        order.append(idx.numpy().reshape(-1, 10))
    order = np.stack(order)
    assert order.size // 10 == config.steps_per_network
    assert np.bincount(order.ravel()).mean() == config.avg_uses_per_trajectory
    return order
