"""Small simulations with known answers, including stage 373's noise replacement."""
import json
import numpy as np
import torch
from inventory import S
from residuals import calculate, scores


def dataset(seed, kind, n, device):
    rng = np.random.default_rng(seed)
    normal = rng.normal
    shared = normal(size=(n,7))
    signals, codes = [], []
    q = np.linalg.qr(normal(size=(8,8)))[0]
    for view in range(2):
        private = normal(size=(n,1))
        observed = np.column_stack([shared+.04*normal(size=shared.shape),private,normal(size=(n,8))])
        z = np.column_stack([shared,normal(size=n)*.1])
        if kind == "drop":
            z[:,6] = 0.
        elif kind == "replace":
            z[:,6] = private[:,0]
        elif kind == "bend":
            # Smooth triangular map. Subtract the same term to invert.
            z[:,6] += 1.5*np.sin(3*z[:,0]+z[:,1])
            np.testing.assert_allclose(z[:,6]-1.5*np.sin(3*z[:,0]+z[:,1]),shared[:,6],atol=1e-12)
        elif kind != "intact":
            raise ValueError(kind)
        codes.append(z@q)
        signals.append(observed @ np.linalg.qr(normal(size=(16,16)))[0])
    return [torch.tensor(np.stack(a,1),device=device,dtype=torch.double) for a in (codes,signals)]


def main():
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = {}
    for kind in ("intact","drop","replace","bend"):
        rows = []
        for seed in range(10):
            code, features = dataset(seed, kind, 3000, device)
            predictions = calculate(code,features,features,2000)
            score = scores(predictions)
            assert np.isfinite(list(score.values())).all()
            rows.append(score)
        result[kind] = rows
        print(kind, "scan/size flags", [sum(r[k]>.50 for r in rows) for k in ("scan","scaled")],
              "largest shuffled",max(abs(r["scan_shuffled"]) for r in rows),flush=True)
    (S/"controls.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
