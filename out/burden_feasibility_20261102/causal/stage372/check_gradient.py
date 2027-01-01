"""Independent CPU calculation on the first saved network. No outcome files."""
import os
import sys

import numpy as np
import torch

from volume import BANK, HERE, ROOT, D, KEYS, runs


def main():
    os.chdir(ROOT)
    sys.path[:0] = [str(D), str(ROOT)]
    import code_audit
    from residual_bank import remove_anatomy

    torch.set_num_threads(2)
    name, folder = next(runs())
    _, model, pool, _, step = code_audit.load_run(folder, "cpu")
    assert step == 20000
    model.requires_grad_(False)
    pool.requires_grad_(False)
    mask = (np.load(BANK / "train_flair.npy", mmap_mode="r")[:200] != 0).mean(0) >= 0.5
    with np.load(HERE / "blind" / f"{name}.npz") as results:
        saved, standardized, expected = results["raw"], results["z"], results["metrics"]
    for i, key in enumerate(KEYS):
        # Recover the fixed affine calibration from the two saved outputs.
        raw = saved[i].astype(float)
        z = standardized[i].astype(float)
        sd = raw.std(0) / z.std(0)
        mu = raw.mean(0) - z.mean(0) * sd
        assert np.max(abs((raw - mu) / sd - z)) < 1e-5
        mu, sd = map(lambda a: torch.from_numpy(a).float(), (mu, sd))
        data = np.load(BANK / f"basis_{key}.npz")
        mean, basis = data["mean"], data["basis"][:, :16]
        images = np.load(BANK / f"train_{key}.npy", mmap_mode="r")
        scale = float(np.std([remove_anatomy(x, mask, mean, basis) for x in images[:200]]))
        mean, basis = map(torch.as_tensor, (mean, basis))
        x = torch.tensor(np.load(BANK / f"test_{key}.npy", mmap_mode="r")[0], dtype=torch.float32)
        res = torch.tensor(np.load(BANK / f"test_{key}_res.npy", mmap_mode="r")[0], dtype=torch.float32)
        brain = (x != 0)
        enc = model.encoder_v1 if i == 1 and model.encoder_v1 is not None else model.encoder

        def f(values):
            image = x.clone()
            image[brain] = values
            delta = (image[mask] - values.mean()) / values.std(correction=0) - mean
            residual = (delta - basis @ (basis.T @ delta)) / scale
            channel = res.clone()
            channel[mask] += residual - residual.detach()
            h = enc(torch.stack([image, channel])[None])
            code = pool.head(pool.pooled_view(h, i))[0, :8]
            return torch.nn.functional.normalize((code - mu) / sd, dim=0)

        jac = torch.autograd.functional.jacobian(f, x[brain]).double()
        # Factor the rectangular derivative directly, without explicitly projecting.
        sv = torch.linalg.svdvals(jac)
        gap = abs(float(sv[:7].log2().sum()) - expected[i, 0, 0])
        print(key, "absolute log-volume difference", gap, "radial ratio", float(sv[7] / sv[6]))
        assert gap < .05 and sv[7] / sv[6] < 1e-4


if __name__ == "__main__":
    main()

