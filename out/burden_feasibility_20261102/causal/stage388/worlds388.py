"""The fixed made-up worlds of check 4, word for word as the author of the rules gave them (28 December 2026, 09:26 GMT). Only this file's first function is theirs; the rest feeds them to lacks388.py unchanged.

    python worlds388.py OUT.json
"""
import numpy as np
def world(seed, bend, K, wb=None, wn=.25, kind="half"):
    wb = bend if wb is None else wb
    rng=np.random.default_rng(seed); ntr,nnew=1121,431; n=ntr+nnew
    z=rng.standard_normal((n,K))
    def mix(d_in,d_out,bend):
        A=rng.standard_normal((d_in,64+2*d_in))/np.sqrt(d_in); b=rng.uniform(-1,1,64+2*d_in); C=rng.standard_normal((64+2*d_in,d_out))/np.sqrt(64+2*d_in); L=rng.standard_normal((d_in,d_out))/np.sqrt(d_in)
        def f(x):
            h=np.tanh(1.5*x@A+b)@C*2; l=x@L; return (1-bend)*l/l.std(0)+bend*h/h.std(0)
        return f
    def noisy(f,x,s): return f(x)+s*rng.standard_normal((len(x),f(x[:2]).shape[1])), f(x)+s*rng.standard_normal((len(x),f(x[:2]).shape[1]))
    glob=np.arange(6); loc=np.array_split(np.arange(6,K),16)
    reg=[]; reg2=[]
    for r in range(16):
        S=np.r_[glob,loc[r],loc[(r+1)%16][:max(1,len(loc[r])//2)]]
        reg.append(noisy(mix(len(S),32,bend),z[:,S],.25)); reg2.append(noisy(mix(len(S),32,bend),z[:,S],.25))
    keep=dict(all=np.arange(K))
    if kind=="half": keep["half"]=np.r_[glob,np.arange(6,K)[::2]]
    else: keep["fifth_lost"]=np.r_[glob,[k for i,k in enumerate(range(6,K)) if i%5]]
    whole={name:noisy(mix(len(k),512,wb),z[:,k],wn) for name,k in keep.items()}
    return reg, reg2, whole     # each region and each whole-brain code: (T1 numbers, FLAIR numbers); people 0 to 1,120 train, the last 431 are new


WORLDS = ((1, 1.0, 100), (2, .5, 60), (3, 1.0, 200), (4, 0.0, 100), (11, .3, 100, 1.0, .25, "fifth"), (12, 1.0, 100, .3, .25, "fifth"), (14, .6, 150, .8, .25, "fifth"))
RANGES = {"all": (-.03, .03), "fifth_lost": (.07, .14), "half": (.19, .29)}   # RULES.md, unchanged

if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    import lacks388 as L
    rows = []
    for w in WORLDS:
        reg, _, whole = world(*w)
        regions = np.concatenate([np.stack(r) for r in reg], 2)
        tr = L.things(regions, L.REGIONS, L.TRAIN)[0]
        for name, code in whole.items():
            code = np.stack(code)
            tw = L.things(code, 1, L.TRAIN)[0]
            a, b = L.r2(tr, L.predict(code, tr), L.TRAIN)[0].mean(), L.r2(tw, L.predict(regions, tw), L.TRAIN)[0].mean()
            low, high = RANGES[name]
            ok = bool(low <= round(b - a, 2) <= high)
            rows.append(dict(world=str(w), kind=name, things=[tr.shape[1], tw.shape[1]], A=float(a), B=float(b), gap=float(b - a), ok=ok))
            print(f"WORLD {w} {name}: things {tr.shape[1]} / {tw.shape[1]}, A {a:.3f}, B {b:.3f}, gap {b - a:+.4f} {'inside' if ok else 'OUTSIDE'} {low} to {high}", flush=True)
    passes = all(r["ok"] for r in rows)
    Path(sys.argv[1]).write_text(json.dumps(dict(rows=rows, passes=passes), indent=1))
    print("CHECK 4", "PASSES" if passes else "FAILS", flush=True)
