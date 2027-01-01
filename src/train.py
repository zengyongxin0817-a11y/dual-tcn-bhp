import time
import hashlib
from registry import project, root, save, sha, stamp
from networks import model, path
import network
import torch
from torch.nn import functional as F


def atomic_torch(data, out, replace=False):
    tmp = out.with_suffix(".partial")
    if not replace and out.exists():
        raise FileExistsError(out)
    with tmp.open("xb") as file:
        torch.save(data, file)
    if replace:
        tmp.replace(out)
    else:
        tmp.rename(out)


def fit(r, b, s, h, order, params):
    pathdir = root / "models" / r / str(b)
    file = pathdir / f"{h}_{s}.json"
    shared = pathdir / f"{s}_order.npz"
    if file.exists():
        raise FileExistsError(file)
    x, w, targets, mask = params
    torch.manual_seed(s)
    net = network.TCN()
    assert sum(t.numel() for t in net.parameters()) == 3153
    initial = hashlib.sha256(
        b"".join(t.detach().numpy().tobytes() for t in net.parameters())
    ).hexdigest()
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    lossfn = F.l1_loss if h == "residual" else F.binary_cross_entropy_with_logits
    y = targets[h]
    start_epoch = 0
    seconds = 0.0
    losses = []
    step = 0
    path600 = path(r, b, s, h, 600)
    out = path(r, b, s, h)

    config = dict(
        inputs=sha(pathdir / "inputs.json"),
        batches=sha(shared),
        initial=initial,
        code=sha(project / "src/train.py"),
        architecture=sha(project / "src/network.py"),
    )
    for epoch in range(start_epoch, 30):
        start = time.perf_counter()
        total = 0.0
        for idx in order[epoch]:
            ids = torch.from_numpy(idx)
            opt.zero_grad(set_to_none=True)
            pred = net(x[ids], w[ids], "C")
            if r == "SPE9":
                loss = lossfn(pred, y[ids])
            else:
                keep = mask[ids]
                assert keep.any()
                loss = lossfn(pred[keep], y[ids][keep])
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
            total += loss.item()
            step += 1
            if step == 600:
                if path600.exists():
                    test = model(path600)
                    for k, v in net.state_dict().items():
                        assert torch.equal(v, test.state_dict()[k])
                else:
                    atomic_torch(net.state_dict(), path600)
        losses.append(total / len(order[epoch]))
        seconds += time.perf_counter() - start
        if (epoch + 1) % 5 == 0:
            print(stamp(), r, b, s, h, epoch + 1, step, losses[-1], seconds, flush=True)
    assert step == order.size // 10 and len(losses) == 30
    if out.exists():
        test = model(out)
        for k, v in net.state_dict().items():
            assert torch.equal(v, test.state_dict()[k])
    else:
        atomic_torch(net.state_dict(), out)
    save(
        file,
        dict(
            utc=stamp(),
            reservoir=r,
            budget=b,
            seed=s,
            head=h,
            steps=step,
            fit_s=seconds,
            parameters=3153,
            losses=losses,
            config=config,
            files={p.name: sha(p) for p in [out, path600]},
        ),
    )
