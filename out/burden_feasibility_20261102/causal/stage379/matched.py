"""Post hoc check adding the true spot or an identically distributed shuffled column."""
import json
import numpy as np
import torch

from attribute import truth, center, center_gains
from inputs import N, V, T, SIDES, configure, features, S, roster, code
from locations import at
from predict import run
from report import freeze_check


def main():
    frozen=freeze_check()
    old=json.loads((S/"attribution_faint.json").read_text())["learned"]
    configure()
    bank="faint"
    where=center(bank)
    inputs=features(bank)
    y=truth(bank)[0][:,3]
    rng=np.random.default_rng(379)
    noise=np.concatenate([rng.permutation(v) for v in np.split(y,[N,N+V])])
    assert len(noise)==N+V+T
    result={}
    for row in roster():
        if row[4]!=bank:
            continue
        n=row[2]
        learned=code(row)
        def record(out,data):
            return dict(**at(data,(35,38,38)),whole4=out["whole"]["4"]["gain"],
                        whole=out["whole_best"]["gain"],local=out["local_best"]["gain"],
                        by_center=[center_gains(data,where)[k]["gain"] for k in SIDES])
        with np.load(S/"blind"/(n+".npz")) as data:
            result[n]={"original":record(frozen[n],data)}
        for kind,col in [("restored",y),("shuffled",noise)]:
            add=torch.as_tensor(col[:,None],device="cuda").expand(2,-1,-1)
            out,data=run(torch.cat([learned,add],2),*inputs)
            result[n][kind]=record(out,data)
        assert abs(old[n]["restored_center"]["4"]["gain"]-result[n]["restored"]["gain"])<1e-6
        if len(result)%5==0:
            print(len(result),"checked",flush=True)
    (S/"matched.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for kind in ("original","restored","shuffled"):
        t=[r[kind] for r in result.values()]
        ranks=[r["rank"] for r in t]
        print(kind,"ranks",min(ranks),np.median(ranks),max(ranks),"top five",sum(j<=5 for j in ranks))
        for key in ("gain","whole4","whole","local"):
            print(key,"median pp",round(100*np.median([r[key] for r in t]),3),
                  "flags at .03",sum(r[key]>=.03 for r in t))


if __name__=="__main__":
    main()
