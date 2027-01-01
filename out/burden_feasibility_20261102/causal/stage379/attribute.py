"""Labeled checks after freezing. None of these quantities are model inputs during scoring."""
import json
import numpy as np
import torch

from report import freeze_check
from inputs import S, OLD, N, V, SIDES, configure, code, roster, features, BANKS, source_hash
from predict import run


def truth(bank):
    path = BANKS[bank]
    x = np.concatenate([np.load(path/f"{part}_zc.npy") for part in ("train","test")]).astype(float)
    keys = ["brain","ventricle","burden","thickness","temporal","lr","sulcal"]
    y = x[:,[0,1,2,5,6,7,8]]
    if bank!="main":
        keys.insert(3,"spot")
        extra = .6*x[:,0]+.8*x[:,3] if bank=="faint" else x[:,3]
        y = np.insert(y,3,extra,axis=1)
    row = next(r for r in roster() if r[4]==bank)
    if bank=="main":
        archive = OLD.parent/(row[3].name+".npz")
    else:
        stage=302 if bank=="faint" else 351
        archive=OLD.parent/f"stage{stage}/bundles"/(row[3].name+".npz")
    with np.load(archive) as a:
        np.testing.assert_allclose(a["z_content"],y[N+V:],rtol=0,atol=1e-5)
        if bank!="main":
            np.testing.assert_allclose(a["z_own"][:,3],x[N+V:,3],atol=1e-5)
    return y,keys,x[N+V:,3]


def center(bank):
    file = "bank302.json" if bank=="faint" else "bank283.json"
    xyz = json.loads((BANKS[bank]/file).read_text())["spot"]["centre"]
    return {k:int(np.ravel_multi_index(np.array(xyz)//k,(64//k,)*3)) for k in SIDES}


def center_gains(data,where):
    out = {}
    for k,i in where.items():
        idx = np.where((data["grid"]==np.array([k,i])).all(1))[0]
        assert len(idx)==1
        summary=data["summary"][idx[0]]
        out[k]=dict(gain=float(summary[:,0].mean()),by_view=summary[:,0].tolist(),
                    shuffled=float(summary[:,1].mean()),base=float(summary[:,2].mean()))
    return out


def read_correction(a,y):
    # Held-out 5-fold linear read, separate for the eight predicted changes in each direction.
    reads=[]
    for v in range(2):
        x=a[:,v].astype(float)
        pred=np.zeros_like(y)
        for val in np.array_split(np.random.default_rng(379).permutation(len(y)),5):
            tr=np.ones(len(y),bool)
            tr[val]=False
            z=(x-x[tr].mean(0))/np.maximum(x[tr].std(0),1e-10)
            w=np.linalg.solve(z[tr].T@z[tr]+np.eye(x.shape[1]),z[tr].T@(y[tr]-y[tr].mean()))
            pred[val]=z[val]@w+y[tr].mean()
        reads.append(float(1-((pred-y)**2).mean()/y.var()))
    return reads


def main():
    scores=freeze_check()
    manifest=json.loads((S/"manifest.json").read_text())
    configure()
    for b in BANKS:
        assert source_hash(S/f"features_{b}.pt")==manifest["banks"][b]
        y,keys,spot_own=truth(b)
        where = center(b) if b!="main" else {}
        gram,loc,idx=features(b)
        result={"oracle":{},"learned":{}}
        for dropped in ["none",*keys]:
            values = y if dropped=="none" else np.delete(y,keys.index(dropped),axis=1)
            x=torch.as_tensor(np.stack([values,values]),dtype=torch.float64,device="cuda")
            r,data=run(x,gram,loc,idx)
            result["oracle"][dropped]=dict(local=r["local_best"],whole=r["whole_best"],center=center_gains(data,where))
        print(b,"all true factor controls checked",flush=True)
        if where:
            for row in roster():
                if row[4]!=b:
                    continue
                name=row[2]
                winner=scores[name]["local_best"]
                with np.load(S/"blind"/(name+".npz")) as d:
                    details = dict(center=center_gains(d,where),hits={},read={})
                    for k in SIDES:
                        q=scores[name]["local"][str(k)]
                        details["hits"][k]=q["cube"]==where[k]
                        details["read"][k]=read_correction(d["inc"+str(k)],spot_own)
                    details["hit"]=details["hits"][winner["scale"]]
                    details["best_read"]=details["read"][winner["scale"]]
                # A diagnostic restoration on the very same images. Same fitter with one extra input.
                if b=="faint":
                    z = code(row)
                    add = torch.as_tensor(y[:,3:4],device=z.device).expand(2,-1,-1)
                    r,a=run(torch.cat([z,add],dim=2),gram,loc,idx)
                    details.update(restored_center=center_gains(a,where),restored_best=r["local_best"],
                                   restored_whole=r["whole_best"])
                result["learned"][name]=details
        (S/f"attribution_{b}.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(b,"done",flush=True)


if __name__=="__main__":
    main()
