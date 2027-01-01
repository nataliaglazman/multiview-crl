"""Made-up people for a trial: stage 433's made-up checkout.   python trial434.py CHECKOUT_ADNI O"""
import sys
from pathlib import Path
import numpy as np
A,O=Path(sys.argv[1]),Path(sys.argv[2]); (O/"local").mkdir(parents=True,exist_ok=True)
t=lambda p:{k:v for k,v in np.load(p,allow_pickle=True).items()}
old,fs=t(A/"stage433/people.npz"),t(A/"stage384/local/people.npz")
rng=np.random.default_rng(0); n=len(old["rows"]); y=np.zeros(n)
at={r:i for i,r in enumerate(fs["rows"])}; Y=(fs["y"]-fs["y"].mean(0))/fs["y"].std(0)
for i,r in enumerate(old["rows"]):
    if r in at: y[i]=Y[at[r],:20].mean()
y/=y.std(); e=lambda:rng.standard_normal(n)
pt=.5*y+e(); far=np.column_stack([e(),e()+.3*pt,pt,.5*pt+.5*y+e(),.4*y+e()]); far[rng.random(n)<.1]=np.nan
near=far.copy(); near[rng.random(n)<.15]=np.nan
cog=.5*pt+.4*y+e(); cog[rng.random(n)<.1]=np.nan
np.savez(O/"local/people.npz",rows=old["rows"],z=np.column_stack([old["z"],rng.integers(0,3,n)]),held=old["held"],cognition=cog,near=near,far=far,fs_rows=fs["rows"],fs_y=fs["y"],**{k:v for k,v in old.items() if k.startswith("lab_")})
print(n,old["held"].sum(),(old["held"]&np.isin(old["rows"],fs["rows"])).sum(),fs["y"].shape)
for s in (42,1,2):
    p=A/f"stage348/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{s}_untrained.npz"; p.parent.mkdir(parents=True,exist_ok=True)
    d=t(next((A/"stage344/exports").glob(f"*_s{s}_step20000.npz")))
    np.savez(p,**{k:(v+rng.normal(0,2*v.std(),v.shape).astype("f4") if k.startswith("code") else v) for k,v in d.items()})
p=A/"stage317/codes/W512_s0.npz"; p.parent.mkdir(parents=True,exist_ok=True); np.savez(p,**d)
