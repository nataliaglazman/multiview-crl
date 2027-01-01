"""Image-only measurement for one checkpoint at a time. The roster is just a batch runner."""
import os
import sys
import time

import numpy as np
import torch

from roster import S, D, OLD, TEST, sha, runs
sys.path[:0] = [str(OLD), str(D), str(D.parents[1])]
import volume as v  # noqa: E402

DEST = S / "blind"


def spectrum(g, z):
    """Seven squared stretches of the normalized code, and the projection onto its tangent plane."""
    radius = torch.linalg.vector_norm(z.double(), dim=-1, keepdim=True)
    u = z.double() / radius
    vec = u.clone()
    vec[:, 0] += torch.where(u[:, 0] >= 0, 1., -1.)
    vec = torch.nn.functional.normalize(vec, dim=1)
    p = (torch.eye(u.shape[1], device=u.device, dtype=u.dtype)[None, 1:]
         - 2 * vec[:, 1:, None] * vec[:, None, :]) / radius[:, None]
    return torch.linalg.eigvalsh(p @ g.double() @ p.mT), p


def derivative(encode, batch, proc, mean, sd, directions, cov):
    raw, x, err = proc.input(batch)
    out = encode(x)
    z = (out - mean) / sd
    jac = torch.stack([torch.autograd.grad(z[:, j].sum(), raw, retain_graph=j < z.shape[1]-1)[0] * (raw != 0)
                       for j in range(z.shape[1])], 1)
    z = z.detach()
    proj = (jac.flatten(0, 1) @ directions.T).view(len(batch), z.shape[1], -1)
    g = jac @ jac.mT
    ev, p = spectrum(g, z)
    shaped = torch.linalg.eigvalsh(p @ (proj @ proj.mT).double() @ p.mT)
    reference = torch.linalg.eigvalsh(p @ cov @ p.mT)
    return out.detach(), torch.stack([ev, shaped, reference], 1), err


def view(model, pool, index, data):
    train, test, proc, directions = data

    def encode(x):
        return pool.head(pool.pooled_view(model._encode(x, 1, index), index))[:, :pool.units]

    with torch.no_grad():
        fit = torch.cat([encode(x.float()) for x in train.split(16)])
        sd, mean = torch.std_mean(fit, dim=0)
        sd += 1e-6
        zfit = (fit - mean) / sd
        cov = torch.cov(zfit.double().T)
        cov += (1e-6 * cov.diagonal().mean()) * torch.eye(len(mean), device=fit.device)
        # The full replay is only for the identity check and recovery audit.
        raw = torch.cat([encode(x.float()) for x in test.split(16)])
    sample = test[torch.tensor(TEST, device=test.device)]
    batches = [derivative(encode, x.float(), proc, mean, sd, directions, cov) for x in sample.split(16)]
    out, eig = [torch.cat(xs) for xs in list(zip(*batches))[:2]]
    err = torch.stack([b[-1] for b in batches]).max()
    gap = ((out - raw[TEST]) / sd).abs().max()
    assert gap < .0001 and err < .05, (gap, err)
    assert torch.isfinite(eig).all() and (eig[..., -1] > 0).all()
    assert (eig[..., 0] >= -1e-7 * eig[..., -1]).all()
    return [a.cpu().numpy() for a in (fit, raw, eig, err, gap)]


def main():
    os.chdir(v.ROOT)
    import warm
    import code_audit

    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    DEST.mkdir(exist_ok=True)
    version = sha(S / "measure.py")
    print("Image-only inference", torch.cuda.get_device_name(), flush=True)
    cells = warm.interior_cells(v.BANK)
    warm.interior_cells = lambda root: cells
    data = []
    flair = np.load(v.BANK / "train_flair.npy", mmap_mode="r")
    mask = torch.as_tensor((flair[:200] != 0).mean(0) >= .5, device=device)
    for key in v.KEYS:
        training = v.scans("train", key, v.CAL, device)
        testing = v.scans("test", key, v.N, device)
        proc = v.Residual(key, mask, training)
        dirs = training[:, 0].float().flatten(1)
        dirs.sub_(dirs.mean(0)).div_((v.CAL-1)**.5)
        data.append((training, testing, proc, dirs))
    for i, (_, _, name, path) in enumerate(runs(), 1):
        t = time.monotonic()
        dest = DEST / f"{name}.npz"
        digest = sha(path / "model.pt")
        if dest.is_file():
            with np.load(dest) as d:
                assert d["model"] == digest and d["program"] == version and d["source"] == sha(OLD/"volume.py")
            continue
        report, model, pool, residual, step = code_audit.load_run(path, device)
        a = report["args"]
        assert (v.ROOT / a["bank"]).resolve() == v.BANK and a["t1key"] == v.KEYS[0]
        assert step == 20000 and pool.units == 8 and residual and a["pool"] == "tail"
        model.requires_grad_(False)
        pool.requires_grad_(False)
        fit, raw, eig, err, gap = map(np.stack, zip(*(view(model, pool, j, d) for j, d in enumerate(data))))
        assert eig.shape == (2, len(TEST), 3, pool.units-1)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, model=digest, program=version, source=sha(OLD/"volume.py"), train=fit, raw=raw,
                 eig=eig, error=err, gap=gap, test=TEST)
        tmp.replace(dest)
        print(i, name, f"{time.monotonic()-t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
