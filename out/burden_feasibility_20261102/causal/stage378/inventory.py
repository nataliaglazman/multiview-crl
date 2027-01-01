"""Paths only. This module has no access to outcome tables."""
from pathlib import Path
import hashlib
import sys
import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
ROOT = D.parents[1]
OLD = S.parent / "stage373"
sys.path.insert(1, str(OLD))
from roster import runs, TEST as TEST  # noqa: E402
from extra_runs import extra  # noqa: E402

BANKS = {k: D/("bank_causal_nofield_fixedpos"+tag) for k,tag in
         (("main",""),("faint","_s302a"),("strong","_s283h_s351"))}
SPOT = ("w", "wr", "h11")
KEYS = ("t1_04", "flair")


def challenge():
    for group, token, bank, stage in (("w","s302a","faint",302), ("wr","s302a_nb1999","faint",302),
                                      ("h11","s283h","strong",351)):
        for seed in range(6,16):
            stem = f"ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_{token}_codebatch_predict0_c11_20k_s{seed}"
            yield group, seed, f"{group}_{seed}", D/"runs"/stem, bank, S.parent/f"stage{stage}/bundles"/(stem+".npz")


def roster():
    for g,i,n,p in list(runs())+list(extra()):
        yield g,i,n,p,"main",D/"causal/pool"/(p.name+".npz")
    for g,i,n,p,b,_ in challenge():
        yield g,i,n,p,b,S/"encoders"/(n+".npz")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discrepancy(x,y):
    diff = np.asarray(x,float)-y
    return float((np.sqrt((diff**2).mean(1)) / y.astype(float).std(1)).max())
