"""Check the single archived training code whose convolution precision differed in stage 373."""
import os
import sys
import json

import numpy as np
import torch

from inventory import S, D, ROOT, BANKS, OLD, roster, discrepancy


def verify():
    os.chdir(ROOT)
    sys.path[:0] = [str(D),str(ROOT)]
    import code_audit

    n = "recipe_12"
    _,_,_,p,_,f = next(t for t in roster() if t[2] == n)
    device = torch.device("cuda")
    _,model,pool,residual,step = code_audit.load_run(p,device)
    assert residual and step == 20000
    with np.load(f) as a, np.load(OLD/"blind"/(n+".npz")) as d:
        x = np.stack([np.load(BANKS["main"]/("train_"+k+s+".npy"),mmap_mode="r")[:512]
                      for k in ("t1_04","flair") for s in ("","_res")]).reshape(2,2,512,64,64,64)
        def replay(tf32,batch):
            torch.backends.cudnn.allow_tf32 = tf32
            z = []
            for j in (0,1):
                out = []
                for part in torch.from_numpy(x[j]).transpose(0,1).split(batch):
                    h = model._encode(part.contiguous().to(device).float(),1,j)
                    out.append(pool.head(pool.pooled_view(h,j))[:,:8])
                z.append(torch.cat(out).cpu().numpy())
            return np.stack(z)
        with torch.no_grad():
            rms = discrepancy(replay(True,32), a["code_train"][:,:512])
            rms2 = discrepancy(replay(False,16),d["train"])
    print("Training replay",rms,rms2,flush=True)
    assert max(rms,rms2) <= .001
    (S/"precision.json").write_text(json.dumps({n:[rms,rms2]})+"\n")


if __name__ == "__main__":
    verify()
