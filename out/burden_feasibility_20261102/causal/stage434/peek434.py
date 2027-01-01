import sys,numpy as np,glob
A=sys.argv[1]
fs=glob.glob(A+"/stage348/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s42_untrained.npz")+[A+"/stage317/codes/W512_s0.npz",A+"/stage317/codes/P64_s0.npz",A+"/stage433/people.npz",A+"/stage384/local/people.npz"]
for f in fs:
    d=np.load(f,allow_pickle=True)
    print(f.split("/adni/")[-1]); 
    for k in d.files: print("  ",k,d[k].shape,d[k].dtype)
p=np.load(A+"/stage433/people.npz",allow_pickle=True); print("held",p["held"].sum(), "nan in y",np.isnan(p["y"]).sum() if p["y"].dtype.kind=="f" else None)
for k in p.files:
    if k.startswith("lab"): print(k,"classes",len(np.unique(p[k].astype(str))))
