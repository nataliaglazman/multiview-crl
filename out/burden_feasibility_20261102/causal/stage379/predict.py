"""Fit nested scan predictions, withholding the last 1,000 people from all choices."""
import numpy as np
import torch

from inputs import N, V, T, SIDES, POOLS


def perm(device):
    return torch.as_tensor(np.random.default_rng(379).permutation(T),device=device)


def kernel_parts(code, gram):
    x = (code-code[:N].mean(0))/code[:N].std(0,correction=0).clamp_min(1e-8)
    linear = x @ x[:N].T / x.shape[1]
    distances = (x.square().mean(1)[:,None]+linear[:N].diagonal()[None,:]-2*linear).clamp_min(0)
    raw = gram[0,:,:N]/gram[0,:N,:N].diagonal().mean()
    return 1+linear,distances,raw


def solve(k,ridge):
    u = k[:N].clone()
    u.diagonal().add_(ridge)
    return torch.cholesky_inverse(torch.linalg.cholesky(u))


def losses(w, target, start, count):
    # For each person and resolution, ||y_i - w_i Y_train||^2, using image inner products.
    ev = slice(start,start+count)
    diag = target[:,ev,ev].diagonal(dim1=-1,dim2=-2)
    denom = diag.mean(1)-target[:,ev,ev].mean((1,2))
    a = w.float()
    left = target[:,:N,:N].float()
    cross = target[:,ev,:N].float()
    # One matrix of test weights can be used at every resolution.
    if a.ndim==2:
        a = a[None,:,:].expand(len(target),-1,-1)
    error = diag+((a @ left-2*cross)*a).sum(2,dtype=torch.float64)
    return (error/denom[:,None]).T


def full(code, source, target):
    lin,d2,raw = kernel_parts(code,source)
    val = slice(N,N+V)
    test = slice(N+V,None)
    candidates = []
    for gamma in (.05,.5):
        kernel = lin + torch.exp(-gamma*d2)
        for penalty in (.0001,.01,.3):
            inv = solve(kernel,penalty)
            loss = losses(kernel[val] @ inv,target,N,V)
            candidates.append((loss.mean().item(),gamma,penalty,loss))
    _,gamma,penalty,base_val = min(candidates,key=lambda t:t[0])
    k = lin + torch.exp(-gamma*d2)
    inv = solve(k,penalty)
    w = k[test] @ inv
    base_test = losses(w,target,N+V,T)
    grid = (0.,.01,.3,10.)
    errors, fits = [base_val], [inv]
    for weight in grid[1:]:
        a = k+weight*raw
        oi = solve(a,penalty)
        errors.append(losses(a[val] @ oi,target,N,V))
        fits.append(oi)
    opts = torch.stack(errors)
    ids = opts.mean(1).argmin(0)
    val_loss = opts[ids,:,torch.arange(len(ids),device=ids.device)].T
    weights = torch.tensor(grid,device=ids.device,dtype=k.dtype)[ids]
    selected = torch.stack(fits)[ids]
    test_loss = []
    for values in (raw[test],raw[test][perm(k.device)]):
        aug = (k[test][None,:,:]+weights[:,None,None]*values[None,:,:]) @ selected
        test_loss.append(losses(aug,target,N+V,T))
    gains = torch.stack((base_test-test_loss[0],base_test-test_loss[1],1-base_test),2)
    info = dict(gamma=gamma,penalty=penalty,weight=weights.tolist())
    # Residual operators. Exact leave-one-out for a fixed kernel on the fitting set.
    train_err = inv/inv.diagonal()[:,None]
    predict = k[N:] @ inv
    return base_val-val_loss,gains,info,train_err,predict


def local_scores(err,inc,y):
    variance = (y-y.mean(0)).square().sum(2).mean(0)
    assert (variance>1e-10).all()
    base = err.square().sum(2)/variance
    gain = (inc*(2*err-inc)).sum(2)/variance
    return gain,1-base


def local(view, loc, train_err, predict):
    m,c = loc.shape[2:]
    x = loc.reshape(len(loc),-1)
    tr = (train_err.float() @ x[:N]).reshape(N,2,m,c)
    ev = (x[N:]-predict.float() @ x[:N]).reshape(V+T,2,m,c)
    left,right = tr[:,view].transpose(0,1),tr[:,1-view].transpose(0,1)
    s = left.transpose(1,2) @ left
    diag = s.diagonal(dim1=1,dim2=2)
    diag.add_(.05*diag.mean(1,keepdim=True).clamp_min(1e-10))
    beta = torch.linalg.solve(s,left.transpose(1,2) @ right)
    inc = (ev[:,view].transpose(0,1) @ beta).transpose(0,1)
    err = ev[:,1-view]
    y = loc[N:,1-view]
    val,_ = local_scores(err[:V],inc[:V],y[:V])
    test,r2 = local_scores(err[V:],inc[V:],y[V:])
    shuffled,_ = local_scores(err[V:],inc[V:][perm(x.device)],y[V:])
    return val,torch.stack([test,shuffled,r2],2),inc[V:]


def metrics(t):
    # Test sample x prediction direction x (gain, shuffled gain, baseline R2)
    x = t[:,:,0].double()
    u = x.mean(1)
    a = u.mean().item()
    half = 1.96*u.std().item()/np.sqrt(len(u))
    return dict(gain=a,low=a-half,high=a+half,base=t[:,:,2].mean().item(),
                aug=t[:,:,2].mean().item()+a,shuffled=t[:,:,1].mean().item(),
                t1_to_flair=x[:,0].mean().item(),flair_to_t1=x[:,1].mean().item(),
                first=u[:len(u)//2].mean().item(),second=u[len(u)//2:].mean().item(),
                flag=bool(a>=.03 and a-half>0),positive=bool(a-half>0))


def run(z,gram,loc,indices):
    fg,ft,lv,lt,settings,inc = [],[],[],[],[],[]
    for v in range(2):
        val,test,info,e,p = full(z[v],gram[v],gram[1-v])
        a,b,c = local(v,loc,e,p)
        fg.append(val)
        ft.append(test)
        lv.append(a)
        lt.append(b)
        settings.append(info)
        inc.append(c)
    fv = torch.stack(fg).mean((0,1))
    tv = torch.stack(lv).double().mean((0,1))
    ft,lt = torch.stack(ft,2),torch.stack(lt,2)
    inc = torch.stack(inc,2)
    entry = {"settings":settings}
    saved = {"grid":indices,"validation":tv,"summary":lt.mean(0),"full":ft}
    for label,scales,val,test in [("whole",POOLS,fv,ft),("local",SIDES,tv,lt)]:
        record = {}
        for i,k in enumerate(scales):
            candidates = torch.where(indices[:,0]==k)[0] if label=="local" else torch.tensor([i],device=val.device)
            best = candidates[val[candidates].argmax()].item()
            fields = dict(scale=k,val=val[best].item(),index=best,**metrics(test[:,best]))
            fields["mean_gain"] = test[:,candidates,:,0].mean().item()
            if label=="local":
                fields["cube"] = indices[best,1].item()
                saved[f"test{k}"] = test[:,best]
                saved[f"inc{k}"] = inc[:,best]
            record[str(k)] = fields
        entry[label] = record
        entry[label+"_best"] = max(record.values(),key=lambda f:f["val"])
        entry[label+"_mean"] = float(np.mean([q["mean_gain"] for q in record.values()]))
    return entry, {k:a.cpu().numpy() for k,a in saved.items()}
