"""Post-freeze diagnostic. How well do the image features and selected residuals see the omitted factor?"""
import json
import numpy as np
from inventory import S, D, roster, challenge
from judge import frozen


def column_r2(x,y):
    # Standard least squares R² on held-out folds with a unit ridge penalty.
    prediction = np.zeros_like(y)
    for te in np.array_split(np.random.default_rng(378).permutation(len(x)),5):
        tr = np.ones(len(x),bool)
        tr[te] = False
        z = (x - x[tr].mean(0))/x[tr].std(0)
        target = y - y[tr].mean(0)
        prediction[te] = z[te] @ np.linalg.solve(z[tr].T @ z[tr]+np.eye(z.shape[1]),z[tr].T@target[tr])+y[tr].mean(0)
    return 1 - ((prediction-y)**2).mean(0)/y.var(0)


def top_r2(z,y):
    x = (z-z.mean(0))/z.std(0)
    t = (y-y.mean(0))/y.std(0)
    return ((x.T@t)/len(x))**2


def main():
    scores = frozen()
    archive = {n:p for _,_,n,_,_,p in challenge()}
    targets = {}
    out = {}
    for g,seed,n,p,b,f in roster():
        if g not in ("tau1","w","wr","h11"):
            continue
        src = archive.get(n, D/"causal"/(p.name+".npz"))
        with np.load(src) as a:
            y = a["z_own"].astype(float)
            names = json.loads(str(a["meta"]))["content_factor_names"]
        if b not in targets:
            targets[b] = y
            with np.load(S/f"images_{b}.npz") as a:
                observed = np.stack([column_r2(x.astype(float),y) for x in a["test"]])
            out[b] = dict(factors=names,features_r2=observed.tolist(),models={})
        np.testing.assert_allclose(targets[b],y,rtol=0,atol=1e-6)
        k = int(float(scores[n]["from_flair"]) > float(scores[n]["from_t1"]))
        with np.load(S/"blind"/(n+".npz")) as a:
            projected = a["scan"][:,k,0,:]
        out[b]["models"][n] = top_r2(projected,y).tolist()
    (S/"visibility.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for b,info in out.items():
        matrix = np.array(list(info["models"].values()))
        for j,k in enumerate(info["factors"]):
            if k in ("burden","sulcal","spot"):
                print(b,k,"image pattern R²",np.round(np.array(info["features_r2"])[:,j],4),
                      "residual signal median R²",np.round(np.median(matrix[:,:,j],axis=0),4),
                      "max", round(matrix[:,:,j].max(),4))


if __name__ == "__main__":
    main()
