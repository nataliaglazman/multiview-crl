"""One-model label-free residual diagnostic. Never accepts another encoder or any labels."""
import numpy as np
import torch

from inventory import TEST


def fit_predict(x, y, q):
    """One fit for all targets. Kernel ridge fits what linear regression left."""
    design = torch.cat([torch.ones_like(x[:, :1]),x],1)
    design_q = torch.cat([torch.ones_like(q[:, :1]),q],1)
    beta = torch.linalg.pinv(design) @ y
    kernel = torch.cdist(x,x).square_().mul_(-.5/x.shape[1]).exp_()
    kernel.diagonal().add_(.01)
    pred = torch.cholesky_solve(y - design @ beta, torch.linalg.cholesky(kernel))
    weights = torch.cdist(q,x).square_().mul_(-.5/x.shape[1]).exp_()
    return design_q @ beta + weights @ pred


def residuals(code, features, n):
    """Rows are training subjects then test subjects. Feature axes are scan, coordinate."""
    nrows = len(code)
    assert nrows == len(features) and features.ndim == 3
    flat = features.flatten(1)
    err = torch.empty_like(flat)
    for fold in torch.tensor_split(torch.as_tensor(np.random.RandomState(1).permutation(n),device=code.device),5):
        fit = torch.ones(n,dtype=torch.bool,device=code.device)
        fit[fold] = False
        err[fold] = flat[fold] - fit_predict(code[:n][fit],flat[:n][fit],code[fold])
    err[n:] = flat[n:] - fit_predict(code[:n],flat[:n],code[n:])
    return err.view_as(features)


def standardize(x,n):
    m = x[:n].mean(0)
    sd = x[:n].std(0,correction=0)
    return (x-m) / torch.where(sd>1e-8,sd,1.)


def whitener(x):
    cov = x.T @ x/(len(x)-1)
    ridge = .1*cov.diagonal().mean()
    e,v = torch.linalg.eigh(cov)
    return (v / torch.sqrt((e+ridge).clamp_min(1e-12))) @ v.T


def projections(err, signal, n, relative=False):
    """Learn directions using training people only. Return held-out errors and their normalization."""
    left,right = (err-err[:n].mean(0)).unbind(1)
    a,b = (signal-signal[:n].mean(0)).unbind(1)
    wa,wb = (whitener(t[:n]) for t in ((a,b) if relative else (left,right)))
    cov = left[:n].T @ right[:n]/(n-1)
    u,_,vt = torch.linalg.svd(wa @ cov @ wb,full_matrices=False)
    pa,pb = wa @ u[:,0],wb @ vt[0]
    y = torch.stack([left[n:]@pa,right[n:]@pb],1)
    scale = torch.stack([a[n:]@pa,b[n:]@pb],1) if relative else y
    return torch.stack([y,scale],1)


def strength(proj, idx=None, shuffle=False):
    # Row, conditioning view, value or reference, scan direction.
    data = proj if idx is None else proj[idx]
    centered = data - data.mean(0)
    x,y = centered[:,:,0].transpose(2,0,1)
    if shuffle:
        y = y[np.random.default_rng(378).permutation(len(y))]
    scale = np.std(centered[:,:,1],axis=0).prod(1)
    return (x*y).mean(0) / np.maximum(scale,1e-12)


def feature_scores(x, scan, n):
    """code shape (people, 2, m), scan shape (people, 2, d). No model ID."""
    x,scan = standardize(x,n),standardize(scan,n)
    residual = [residuals(view,scan,n) for view in x.unbind(1)]
    return residual,scan


def calculate(x, image, gap, n):
    # Use the same solves for images and internal features. Columns of the target fit independently.
    k = image.shape[-1]
    errors, signal = feature_scores(x,torch.cat((image,gap),2),n)
    raw, internal = signal[:,:,:k],signal[:,:,k:]
    image_err, gap_err = [e[:,:,:k] for e in errors], [e[:,:,k:] for e in errors]
    own = torch.stack([gap_err[0][:,0],gap_err[1][:,1]],1)
    output = {"scan":[projections(e,raw,n) for e in image_err],
              "scaled":[projections(e,raw,n,True) for e in image_err],
              "backbone":[projections(e,internal,n) for e in gap_err],
              "separate":[projections(own,internal,n)]}
    return {name:torch.stack(proj,1).cpu().numpy() for name,proj in output.items()}


def scores(predictions):
    out = {}
    for key, proj in predictions.items():
        assert np.isfinite(proj).all()
        score = strength(proj)
        out[key] = float(score.max())
        out[key+"_shuffled"] = float(strength(proj,shuffle=True).max())
        if key == "scan":
            out["from_t1"],out["from_flair"] = map(float,score)
            out["subset"] = float(strength(proj, TEST).max())
            out["half1"] = float(strength(proj,slice(0,500)).max())
            out["half2"] = float(strength(proj,slice(500,None)).max())
    return out
