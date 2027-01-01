"""Whole-scan patterns using training images alone. Standardize each scan within foreground."""
import time
import numpy as np
import torch
from inventory import S, BANKS, KEYS


def standardized(file):
    x = torch.tensor(np.load(file), device="cuda", dtype=torch.float32).flatten(1)
    for chunk in x.split(100):
        mask = chunk != 0
        count = mask.sum(dim=1, keepdim=True)
        chunk.sub_(chunk.sum(1,keepdim=True) / count).mul_(mask)
        chunk.div_((chunk.square().sum(1,keepdim=True)/count).sqrt())
    return x


def components(bank,key):
    x = standardized(bank/f"train_{key}.npy")
    mu = x.mean(0)
    x -= mu
    assert x.shape == (2000,64**3)
    gram = (x @ x.T).double()
    eig,u = torch.linalg.eigh(gram)
    s = eig[-64:].flip(0).sqrt()
    us = u[:, -64:].flip(1)
    vec = (us/s).float().T @ x
    assert (vec@vec.T-torch.eye(64,device="cuda")).abs().max() < .002
    train = x @ vec.T
    assert (train - us*s).std() < .001*train.std()
    del x
    y = standardized(bank/f"test_{key}.npy")
    test = (y-mu) @ vec.T
    assert test.shape == (1000,64) and torch.isfinite(test).all() and test.std(0).min()>0
    return tuple(a.cpu().numpy() for a in (train,test,s**2/gram.trace()))


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    for b,bank in BANKS.items():
        t = time.time()
        train,test,share = map(np.stack,zip(*(components(bank,key) for key in KEYS)))
        np.savez(S/f"images_{b}.npz",train=train,test=test,share=share)
        print(b,round(time.time()-t,1),"s",share.sum(1),flush=True)
