"""CPU check of direct image predictions and all selected scores, after the freeze."""
import json
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from report import S, OLD, freeze_check, digest


def independent_predictions():
    import sys
    sys.path.insert(0,str(OLD))
    from inventory import roster, KEYS, BANKS
    import torch
    data = torch.load(S/"features_main.pt",mmap=True,weights_only=True)
    n = 1500
    h = slice(n,2000)
    q = slice(2000,None)
    group,_,name,_,_,f = next(roster())
    d = json.loads((S/"blind"/(name+".json")).read_text())["result"]
    assert group=="plain"
    with np.load(f) as a:
        x = np.concatenate([a["code_train"],a["code_test"]],axis=1).astype(float)
    # Rebuild only the winning patch and the 16-voxel pooled targets directly from files.
    w = d["local_best"]
    k = w["scale"]
    ids = np.unravel_index(w["cube"],(64//k,)*3)
    pixels = [slice(i*k,(i+1)*k) for i in ids]
    small,wide = [],[]
    for key in KEYS:
        patches,targets = [],[]
        for split in ("train","test"):
            bank = np.load(BANKS["main"]/f"{split}_{key}.npy",mmap_mode="r")
            for j in range(0,len(bank),40):
                a = bank[j:j+40].astype(np.float32)
                mask = a!=0
                count = mask.sum((1,2,3),keepdims=True)
                a = (a-a.sum((1,2,3),keepdims=True,dtype=float)/count)*mask
                a /= np.sqrt((a*a).sum((1,2,3),keepdims=True)/count)
                patches.append(a[(slice(None),*pixels)].reshape(-1,2,k//2,2,k//2,2,k//2).mean((2,4,6)).reshape(-1,8))
                targets.append(a.reshape(-1,4,16,4,16,4,16).mean((2,4,6)).reshape(-1,64))
        small.append(np.concatenate(patches))
        wide.append(np.concatenate(targets))
    out = np.load(S/"blind"/(name+".npz"))
    for j in (0,1):
        z = (x[j]-x[j,:n].mean(0))/x[j,:n].std(0)
        p = z.shape[1]
        cfg = d["settings"][j]
        kernel = 1+z@z[:n].T/p+np.exp(-cfg["gamma"]*cdist(z,z[:n],"sqeuclidean")/p)
        gram = data["gram"][j,0,:,:n].numpy()
        raw = gram/np.mean(np.diag(gram))
        reg = cfg["penalty"]*np.eye(n)
        inv = solve(kernel[:n]+reg,np.eye(n),assume_a="pos")
        y = wide[1-j]
        y = y-y[:n].mean(0)
        a = kernel+cfg["weight"][-1]*raw
        pred = a[q]@solve(a[:n]+reg,y[:n],assume_a="pos")
        base = kernel[q]@inv@y[:n]
        variance = y[q].var(0).sum()
        change = (((y[q]-base)**2-(y[q]-pred)**2).sum(1)/variance).mean()
        gap = abs(change-out["full"][:,-1,j,0].mean())
        print(name,j,"whole 16 refit gap",gap,flush=True)
        assert gap<.0001
        combined=np.hstack([small[j],small[1-j]])
        loo = (inv@combined[:n])/np.diag(inv)[:,None]
        left,right=np.hsplit(loo,2)
        mat=left.T@left
        beta=solve(mat+.05*np.diag(mat).mean()*np.eye(8),left.T@right)
        for sub,label in [(h,"validation"),(q,"test")]:
            src,tgt = np.hsplit(combined[sub]-kernel[sub]@inv@combined[:n],2)
            variance=small[1-j][sub].var(0).sum()
            change = (np.sum(tgt**2)-np.sum((tgt-src@beta)**2))/(len(src)*variance)
            if label=="test":
                gap=abs(change-out[f"test{k}"][:,j,0].mean())
                print(name,j,"patch refit gap",gap,flush=True)
                assert gap<.0001
            else:
                if j==0:
                    val=change/2
                else:
                    assert abs(val+change/2-w["val"])<.0001
        assert np.max(abs(small[j]-data["loc"][:,j,w["index"]].numpy()))<.0001


def main():
    blind=freeze_check()
    for n,row in blind.items():
        with np.load(S/"blind"/(n+".npz")) as a:
            for key in ("whole","local"):
                for scale,info in row[key].items():
                    if key=="whole":
                        u = a["full"][:,info["index"]]
                    else:
                        u = a["test"+scale]
                        grid = a["grid"]
                        ind = np.where(grid[:,0]==int(scale))[0]
                        assert ind[np.argmax(a["validation"][ind])] == info["index"]
                        assert int(grid[info["index"],1])==info["cube"]
                    delta = u[:,:,0].astype(float).mean(1)
                    assert abs(info["gain"]-delta.mean())<1e-7
                    se = delta.std(ddof=1)/len(delta)**.5
                    assert info["flag"] == (delta.mean()>=.03 and delta.mean()>1.96*se)
                    assert abs(info["aug"]-np.mean(u[:,:,2]+u[:,:,0]))<1e-5
    print("130 models, 1300 scale scores checked",flush=True)
    independent_predictions()
    print("Tables verified",digest(S/"scores_before_join.json"),flush=True)


if __name__=="__main__":
    main()
