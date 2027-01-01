"""Sizing for the wider-autoencoder rules (no training): the best linear autoencoder (weighted principal components) of the simulated scans, each scan alone.
Fitted on the bank's 2,000 training subjects; codes of the 1,000 test subjects; rebuilding error on the 400 validation subjects in ae_bank.py's own loss."""
import sys, time, json, numpy as np
R = "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/bank_causal_nofield_fixedpos/"; K = 512; W = (8, 10, 16, 32, 64, 100, 128, 256, 512); out, rep = {}, {}
for v in ("t1_04", "flair"):
    t = time.time(); A = {s: np.load(R + f"{s}_{v}.npy", mmap_mode="r") for s in ("train", "val", "test")}; n = len(A["train"]); mask = np.zeros(64**3)
    for i in range(0, n, 250): mask += (np.asarray(A["train"][i:i+250]).reshape(-1, 64**3) != 0).sum(0)
    keep = np.flatnonzero(mask > 0); w = np.sqrt(mask[keep] / n + .1).astype(np.float32)
    get = lambda s: np.concatenate([np.asarray(A[s][i:i+250]).reshape(-1, 64**3)[:, keep].astype(np.float32) for i in range(0, len(A[s]), 250)])
    X = get("train"); mu = X.mean(0); X -= mu; X *= w; ev, U = np.linalg.eigh((X @ X.T).astype(np.float64)); o = np.argsort(ev)[::-1][:K]; ev, U = ev[o], U[:, o]
    V = (X.T @ (U / np.sqrt(ev)).astype(np.float32)); del X
    out[v] = ((get("test") - mu) * w) @ V; Y = np.concatenate([np.asarray(A["val"][i:i+200]).reshape(-1, 64**3).astype(np.float32) for i in range(0, 400, 200)]); wt = (Y != 0) + .1; tot = wt.sum(1)
    off = np.ones(64**3, bool); off[keep] = False; outside = ((Y[:, off] ** 2) * wt[:, off]).sum(1); Z = Y[:, keep]; C = ((Z - mu) * w) @ V; rows = {}
    for k in (0, *W):
        e = Z - mu - ((C[:, :k] @ V[:, :k].T) / w if k else 0); rows[k] = float((((e ** 2) * wt[:, keep]).sum(1) + outside).__truediv__(tot).mean())
    rep[v] = {"val_loss": rows, "share_of_variance": {k: float(ev[:k].sum() / ev.sum()) for k in W}, "voxels": len(keep), "seconds": round(time.time() - t)}; print(v, json.dumps(rep[v]), file=sys.stderr, flush=True)
np.savez("/tmp/pca306_codes.npz", t1=out["t1_04"].astype(np.float32), flair=out["flair"].astype(np.float32), report=json.dumps(rep))
