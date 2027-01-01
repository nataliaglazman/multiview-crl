"""Replay the 30 scan-only encoders and extend the relative volume test to width 11."""
import os
import sys
import time

import numpy as np
import torch

from inventory import S, ROOT, D, BANKS, KEYS, TEST, challenge, digest, discrepancy
from score import relative_log, mean_fraction


@torch.no_grad()
def forward(enc, x):
    z, gap = [], []
    for batch in x.split(32):
        h = enc.net[:8](batch.float())
        z.append(enc.net[8:](h))
        gap.append(h.mean((2,3,4)))
    return torch.cat(z), torch.cat(gap)


def jacobian(enc, x, train):
    mean = train.mean(0)
    sd = train.std(0) + 1e-6
    result = []
    for batch in x[TEST].split(16):
        raw = batch.float().requires_grad_()
        z = (enc.net(raw)-mean)/sd
        u = torch.nn.functional.normalize(z,dim=1)
        j = torch.stack([torch.autograd.grad(u[:,k].sum(),raw,retain_graph=k+1<u.shape[1])[0].flatten(1)
                         for k in range(u.shape[1])],1)
        j = j * (raw.detach().flatten(1) != 0)[:,None]
        g = j @ j.mT
        vals = torch.linalg.eigvalsh(g.double())
        assert (vals[:,1] > 0).all() and (vals[:,0].abs() < vals[:,-1]*2e-5).all()
        result.append(vals[:,1:].cpu().numpy())
    return np.concatenate(result)


def data(bank):
    return [[torch.as_tensor(np.array(np.load(bank/f"{split}_{key}.npy",mmap_mode="r"))[:,None], device="cuda")
             for split in ("train","test")] for key in KEYS]


def main():
    os.chdir(ROOT)
    sys.path[:0] = [str(D/"causal/stage267"), str(D), str(ROOT/"out/regional_pilot_20261028/shim"), str(ROOT)]
    import warm
    assert digest(D/"causal/stage267/warm.py").startswith("cee2a4d38d02")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    dest = S/"encoders"
    dest.mkdir(exist_ok=True)
    current = None
    print(torch.cuda.get_device_name(),flush=True)
    for group, seed, name, folder, bank, path in challenge():
        start = time.monotonic()
        out = dest/f"{name}.npz"
        checkpoint = digest(folder/"model.pt")
        if out.exists():
            with np.load(out) as a:
                assert a["checkpoint"] == checkpoint and a["script"] == digest(S/"extract.py")
            continue
        if bank != current:
            images = None
            images = data(BANKS[bank])
            current = bank
        rep, model, pool, residual, step = warm.load_ae_run(folder, torch.device("cuda"))
        assert not residual and step == 20000 and pool.units == 11
        assert (ROOT/rep["args"]["bank"]).resolve() == BANKS[bank].resolve()
        model.requires_grad_(False)
        with np.load(path) as a:
            ref = np.stack([a["emb_view1"],a["emb_view2"]])
        tr, te, gt, ge, eig = [], [], [], [], []
        for enc, (x, y) in zip((model.encoder,model.encoder_v1),images):
            torch.backends.cudnn.allow_tf32 = True
            a,b = forward(enc,x)
            c,d = forward(enc,y)
            tr.append(a.cpu().numpy())
            gt.append(b.cpu().numpy())
            te.append(c.cpu().numpy())
            ge.append(d.cpu().numpy())
            torch.backends.cudnn.allow_tf32 = False
            cal,_ = forward(enc,x[:512])
            eig.append(jacobian(enc,y,cal))
        rms = discrepancy(te,ref)
        assert rms <= .001, (name, rms)
        frac = mean_fraction(relative_log(np.stack(eig)))
        assert np.isfinite(frac) and 0 <= frac <= 1
        np.savez(out, code_train=tr, code_test=te, gap_train=gt, gap_test=ge, eig=eig, fraction=frac,
                 checkpoint=checkpoint, script=digest(S/"extract.py"), rms=rms)
        print(name, "replay", f"{rms:.5g}", f"{time.monotonic()-start:.1f}s",flush=True)


if __name__ == "__main__":
    main()
