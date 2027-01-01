import json
from pathlib import Path
B=Path(__file__).resolve().parents[2]/"bundles"; W=Path(__file__).resolve().parents[1]/"width/codes"
d={}
for at,note,st in (("end","60,000 steps",60000),("20000","the copy kept at step 20,000",20000)):
    c=[B/f"c64_{at}_s{s}.npz" for s in range(76,81)]; r=[B/f"report_{at}_s{s}.json" for s in range(76,81)]
    assert all(f.exists() for f in c+r) and {json.loads(f.read_text())["history"][-1]["step"] for f in r}=={st}
    d[f"c64_{at}"]={"units":64,"note":note,"codes":list(map(str,c)),"reports":list(map(str,r))}
con=[W/f"ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c32_20k_a100_s{s}.npz" for s in range(76,81)]; assert all(f.exists() for f in con)
d["known_con32"]={"units":32,"note":"known case: contrastive codes placed as if autoencoders","codes":list(map(str,con)),"reports":[]}
Path(__file__).with_name("sets.json").write_text(json.dumps(d,indent=1))
