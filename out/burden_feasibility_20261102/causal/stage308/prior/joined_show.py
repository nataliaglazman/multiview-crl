import json, os, numpy as np, score as C
S=C.S; R={}; B={}
for h in (0,1):
    R.update(json.load(open(f"joined_read_{h}.json")))
    if os.path.exists(f"joined_bias_{h}.json"): B.update(json.load(open(f"joined_bias_{h}.json")))
one=json.load(open(S.H/"read.json")); eff=json.load(open(S.H/"effects_main.json")); pr=np.mean(eff["control"]["six nothing"]); rm=lambda e: np.sqrt((np.array(e)**2).mean(-1)).mean()
o=np.array([one[n]["both"]["own"] for n in S.RANDOM]); print(f"{'1 code':34s} ventricle {o[:,1].mean():.2f}  thickness {o[:,3].mean():.2f}  sulcal {o[:,6].mean():.2f}  burden {o[:,2].mean():.2f} | unread {np.mean([one[n]['both']['six'] for n in S.RANDOM]):.3f} | bias {np.mean([eff['six'][n] for n in S.RANDOM]):.3f}, one study {rm([eff['six'][n] for n in S.RANDOM]):.3f}")
for v in ("joined","squeezed16","squeezed32"):
    for k in (2,3,5,10,19):
        ks=[q for q in R if q.startswith(f"{k}|") and v in R[q]]
        if not ks: continue
        o=np.array([R[q][v][0] for q in ks]); u=np.mean([R[q][v][1] for q in ks]); e=[B[q][v] for q in ks if q in B]
        print(f"{k:2d} codes, {v:11s} ({len(ks)} sets)     ventricle {o[:,1].mean():.2f}  thickness {o[:,3].mean():.2f}  sulcal {o[:,6].mean():.2f}  burden {o[:,2].mean():.2f} | unread {u:.3f}"+(f" | bias {np.mean(e):.3f}, one study {rm(e):.3f}" if e else ""))
o=np.array([one[n]["both"]["own"] for n in S.FIXED]); print(f"{'no shortcut, 1 code':34s} ventricle {o[:,1].mean():.2f}  thickness {o[:,3].mean():.2f}  sulcal {o[:,6].mean():.2f}  burden {o[:,2].mean():.2f} | unread {np.mean([one[n]['both']['six'] for n in S.FIXED]):.3f} | bias {np.mean([eff['six'][n] for n in S.FIXED]):.3f}, one study {rm([eff['six'][n] for n in S.FIXED]):.3f}")
print("price",round(pr,3))
