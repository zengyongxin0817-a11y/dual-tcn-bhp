"""Validate the release and method invariants without reservoir simulation."""

import argparse
import numpy as np
import torch

from registry import project, root, read, check, ids, seeds, reservoirs, meta, floors, scale
from network import TCN
from networks import batches, predict
from decision import simple
from ablation import make_net, bud


def sources():
    manifest = project / "SHA256SUMS"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, path = line.split("  ", 1)
        check(project / path, digest)
    for name, digest in meta(project / "design/expected.json").items():
        check(root / "plans" / name, digest)
    for r, expected in zip(reservoirs, [(128, 8, 64), (64, 8, 32)]):
        assert tuple(len(ids(r, split)) for split in ["train", "validation", "test"]) == expected
        for budget in [8, 16, 32, 64, 128][: 5 if r == "SPE9" else 4]:
            for s in seeds:
                assert batches(r, budget, s).shape == (30, 25 * budget // 10, 10)
    print("Package hashes, five plan hashes, case splits and batch orders checked.")


def smoke():
    torch.manual_seed(17)
    net = TCN()
    assert sum(p.numel() for p in net.parameters()) == 3153
    assert [c.dilation[0] for c in net.layers] == [1, 2, 4, 8]
    assert 1 + sum((c.kernel_size[0] - 1) * c.dilation[0] for c in net.layers) == 31
    assert [sum(p.numel() for p in make_net(m).parameters()) for m in "BC"] == [3133, 2721]
    x = torch.randn(1, 64, 3, 16)
    w = torch.tensor([0.25, 0.25, 0.5]).expand(1, 64, 3)
    y = net(x, w, "C")
    altered = x.clone()
    altered[:, 40:] += 10
    assert torch.equal(net(altered, w, "C")[:, :40], y[:, :40])
    altered = x.clone()
    altered[:, :9] += 10
    assert torch.equal(net(altered, w, "C")[:, 39:], y[:, 39:])
    y.abs().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.head.bias.fill_(0.5)
    classifier = TCN()
    with torch.no_grad():
        for p in classifier.parameters():
            p.zero_()
    for r in reservoirs:
        low = floors[r]
        p = np.array([[low + 20, low + 10, low + 2]])
        modes = np.array([["orat", "bhp", "lrat"]])
        out = predict(r, [net, classifier], x[:, :3].numpy(), w[:, 0].numpy(), p, modes)
        np.testing.assert_array_equal(out["p"], [[low, low, p[0, 2]]])
        np.testing.assert_array_equal(out["mode"], [["bhp", "bhp", "lrat"]])
        assert np.isnan(out["prob"][0, 2])
        np.testing.assert_allclose(out["raw"], p + 0.5 * scale[r])
        with torch.no_grad():
            classifier.head.bias.fill_(-1)
        out = predict(r, [net, classifier], x[:, :3].numpy(), w[:, 0].numpy(), p, modes)
        np.testing.assert_allclose(out["p"][0, :2], p[0, :2] + 0.5 * scale[r])
        with torch.no_grad():
            classifier.head.bias.zero_()
        _, m = simple(r, np.array([[low, low + scale[r] / 100, low + 2]]), p, modes)
        assert list(m[0]) == ["bhp", "bhp", "lrat"]
    print(
        "Synthetic unit checks passed: 31-day causal context, gradients, pressure units and mode rules."
    )


def results():
    from pipeline import verify_predictions

    verify_predictions()
    ref = meta(project / "design/benchmark.json")
    scores = read(root / "scores.csv")
    assert len(scores) == 55968
    for r in reservoirs:
        data = scores.query("well=='ALL' and reservoir==@r")
        fields = list(ref[r]["coarse"])
        raw = data[data.budget == 0].set_index("case")
        pred = data[data.budget == bud[r]].groupby("case")[fields].mean()
        assert len(raw) == len(pred) == len(ids(r, "test"))
        assert data[data.budget == bud[r]].groupby("case").seed.nunique().eq(3).all()
        for name, table in [("coarse", raw), ("dual_tcn", pred)]:
            expected = ref[r][name]
            for key, value in expected.items():
                np.testing.assert_allclose(
                    table[key].mean(), value, atol=1e-9, rtol=1e-9, err_msg=f"{r} {name} {key}"
                )
        assert (raw.orat_mae > pred.orat_mae).all()
        print(r, "ORAT MAE", raw.orat_mae.mean(), "->", pred.orat_mae.mean())
    print("Main paper benchmarks match. Runtime depends on hardware.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", action="store_true")
    args = parser.parse_args()
    sources()
    smoke()
    if args.results:
        results()
