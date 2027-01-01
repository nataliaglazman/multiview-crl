"""Fixed score comparisons for stage 485. No rows of people leave memory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
from design485 import (A, N, HERE, PRIMARY, REPS, HEAVY, RANDOM, require, differences, fixed,
                       project, inputs, controls, axes, rescan, shift)


@lru_cache(None)
def weights(n):
    return np.vstack([np.ones(n),np.random.default_rng([485,n]).multinomial(n,np.ones(n)/n,2000)])/n


def interval(x):
    require(np.isfinite(x).all(),"nonfinite statistic")
    return [float(x[0]), *np.percentile(x[1:],[2.5,97.5]).tolist()]


def direct(z):
    """Mean Pearson correlation of corresponding coordinates and cosine on training scales."""
    x,y=z
    w=weights(len(x))
    # Scaling a coordinate does not affect correlation. Recenter in every resample.
    a,b=w@x,w@y
    r=(w@(x*y)-a*b)/np.sqrt((w@(x*x)-a*a)*(w@(y*y)-b*b))
    c=(x*y).sum(1)/np.linalg.norm(x,axis=1)/np.linalg.norm(y,axis=1)
    return {"correlation":r.mean(1),"cosine":w@c}


def cross(z,held,folds):
    """Same earlier score as stage 483, with the original 272-person split."""
    a=[]
    for x,y in (z,z[::-1]):
        rows=np.full((len(held),2),np.nan)
        for fit,test in folds:
            tr,ev=fit[held[fit]],test[held[test]]
            xx,yy=(A.agreement.standard(t,tr)[0] for t in (x,y))
            guess=A.agreement.fit_kernel(xx[tr]@xx[tr].T,xx[ev]@xx[tr].T,yy[tr])[0]
            rows[ev]=np.stack([np.square(t).sum(1) for t in (yy[ev]-guess,yy[ev])],axis=1)
        s,b=(weights(int(held.sum()))@rows[held]).T
        a.append(1-s/b)
    return np.mean(a,0)


def geometry(z,y,h,w):
    """Cross-product of anatomy covariances from independent sets, one matrix per view."""
    def cov(x,t):
        return (x-x.mean(0)).T@(t-t.mean(0))/(len(t)-1)
    out=[]
    for block in np.split(y,2,axis=1):
        out.append(np.stack([(cov(v[~h],block[~h])*w)@cov(v[h],block[h]).T for v in z]))
    return out


def signal_fraction(g,qs):
    return sum(((a@q)*q).sum() for a,q in zip(g,qs))/np.trace(g,axis1=1,axis2=2).sum()


def anatomy(x,ctx):
    """Projector kept fixed. Refit the full nonlinear reader for every projection."""
    h,y,w,folds,_=ctx
    m=(y-y.mean(0))/y.std(0)
    pred=np.empty_like(m)
    grid=N.score260.GRIDS["wide"]
    for fit,test in folds:
        a=(x-x[fit].mean(0))/(x[fit].std(0)+1e-12)
        kernel=N.A.Q.kernel_of(a@a.T,a.shape[1],fit,test,grid)
        pred[test]=N.score260.kprime_columns(kernel,m[fit],grid["ridge"])[0]
    t=m[h]
    boot=weights(len(t))
    scores=1-(boot@np.square(t-pred[h]))/(boot@np.square(t)-(boot@t)**2)
    all_y,own=np.split(scores,2,axis=1)
    out={"whole":all_y@w["all"],"independent":own@w["all"],"faint":own@w["faint"]}
    families=np.array([v["family"] for v in N.D.X.LIST])
    for family in N.D.X.FAMILIES:
        out[family]=all_y[:,families==family].mean(1)
    return out


def summarize(values, scalar):
    output={}
    for arm,vals in values.items():
        data={}
        for key,draws in vals.items():
            row={"value":interval(draws)}
            for base in ("intact",*RANDOM):
                if arm!=base and key in values.get(base,{}):
                    row["minus_"+base]=interval(draws-values[base][key])
            data[key]=row
        output[arm]={"measurements":data,"geometry":scalar.get(arm,{})}
    return output


def assess(rows):
    m=rows[PRIMARY]["measurements"]
    stable=all(m[k]["minus_"+ctrl][2]<0 for k in ("scanner","motion") for ctrl in ("intact","matched"))
    gain=all(m["correlation"]["minus_"+ctrl][1]>0 for ctrl in ("intact","matched"))
    preserved=all(m[k]["minus_intact"][1]>-tol for k,tol in (("whole",.005),("independent",.005),("faint",.01)))
    return dict(more_stable=stable,improved_alignment=gain,anatomy_within_margin=preserved,
                useful=stable and gain and preserved)


def validate(name,values,scalar):
    base=values["intact"]
    ref=json.loads((HERE.parent/"stage476/back/netrule.json").read_text())["values"][
        "plain" if name=="original" else "new"]
    for k,s in (("whole","read"),("independent","own"),("faint","faint"),("T1_whole","T1"),
                ("FLAIR_whole","FLAIR"),("predict","agree")):
        gap=abs(base[k][0]-ref[s])
        require(gap<.001,f"reproduction {name} {k} gap {gap}")
    prev=json.loads((HERE.parent/"stage484/results.json").read_text())
    require(abs(base["correlation"][0]-prev["correlation"][name])<.001,"agreement reproduction")
    for v in A.VIEWS:
        require(abs(scalar["intact"]["power_"+v]-prev["contrast"][v]["power_r2"][name])<.003,
                "contrast reproduction")


def compare(name,ctx,clean,altered,repeats,rows,pool):
    h,y,w,folds,power=ctx
    sd=clean[:,~h].std(1,keepdims=True)
    mu=clean[:,~h].mean(1,keepdims=True)
    z,b=(clean-mu)/sd,(altered-mu)/sd
    tr,ref=z[:,~h],z[:,h]
    curve=b-z
    pc=axes(tr)
    d,vis= differences([x/s for x,s in zip(repeats,sd)],rows)
    for key in ("scanner","repeat","motion"):
        div=ref[:len(d[key])].std(1)
        s=shift(d[key]/div[:,None,None,:],ref[:len(div)]/div[:,None,:],
                [pc[:,:0]]*len(div))
        old=json.loads((HERE.parent/"stage484/results.json").read_text())["conditions"][key]
        require(abs(s.mean()-old["standard"][name][0])<.003,"reproduction of "+key)
    arms=fixed(d["scanner"],d["motion"],curve[:,~h])
    full=list(controls(arms[PRIMARY][0],pc,tr))
    heavy={**arms,**{k+str(j):q for k,j,q in full if j<HEAVY}}
    jobs=[]
    for key,q in heavy.items():
        x=project(z,q)
        jobs.append((key,"",np.hstack(x)))
        if key in ("intact",PRIMARY):
            jobs.extend((key,view+"_",a) for view,a in zip(("T1","FLAIR"),x))
        if key==PRIMARY or key not in arms:
            jobs.append((key,"removed_",np.hstack([v@p for v,p in zip(z,q)])))
    futures=[(key,label,pool.submit(anatomy,x,ctx)) for key,label,x in jobs]
    print(name,"nonlinear fits queued",len(futures),flush=True)
    scans=rescan(d,vis,curve[:,~h],ref,pc,tr)
    g=geometry(z,y,h,w["all"])
    vv=ref.var(1).sum()
    values,scalars={},{}
    for k,qs in [*arms.items(),*((tag+str(j),q) for tag,j,q in full)]:
        for q in qs:
            require(np.max(abs(q.T@q-np.eye(q.shape[1])),initial=0)<1e-8,"orthonormality")
        x=project(ref,qs)
        vals=direct(x)
        vals["contrast"]=weights(h.sum())@shift(curve[:,h,None,:],ref,qs)
        scalars[k]=dict(removed=[q.shape[1] for q in qs],variance_removed=1-x.var(1).sum()/vv,
                        association=signal_fraction(g[0],qs),independent_association=signal_fraction(g[1],qs))
        if k in heavy:
            vals["predict"]=cross(project(z,qs),h,folds)
            for view,a in zip(A.VIEWS,range(2)):
                r=A.brightness(project(b[:,h],qs)[a],power[a,h])
                scalars[k]["power_"+view]=r
        values[k]=vals
    print(name,"direct alignment, rescan and geometry done",flush=True)
    for (k,test),x in scans.items():
        if x.ndim==1:
            values[k][test]=weights(len(x))@x
        else:
            for j,a in enumerate(x):
                values[k+str(j)][test]=weights(len(a))@a
    for i,(k,label,f) in enumerate(futures):
        for stat,v in f.result().items():
            values[k][label+stat]=v
        if (i+1)%10==0:
            print(name,i+1,"readers complete",flush=True)
    validate(name,values,scalars)
    controls_report={}
    for kind in RANDOM:
        ids=[kind+str(j) for j in range(REPS)]
        values[kind]={}
        controls_report[kind]={}
        for key in values[ids[0]]:
            a=np.stack([values[k][key] for k in ids if key in values[k]])
            require(len(a) in (HEAVY,REPS),"control count")
            values[kind][key]=a.mean(0)
            controls_report[kind][key]=dict(n=len(a),min=float(a[:,0].min()),max=float(a[:,0].max()))
        scalars[kind]={key:np.mean([scalars[k][key] for k in ids if key in scalars[k]],axis=0).tolist()
                       for key in scalars[ids[0]]}
        for k in ids:
            del values[k]
    report=summarize(values,scalars)
    return dict(scores=report,checks=assess(report),controls=controls_report)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--jobs",type=int,default=8)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    start=time.time()
    ctx,clean,changed,pub,rows=inputs(a.path,a.device)
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for j,name in enumerate(A.MODELS):
            r=compare(name,ctx,clean[j],changed[j],[x[j] for x in pub],rows,pool)
            (HERE/f"{name}.json").write_text(json.dumps(r,indent=1,allow_nan=False)+"\n")
            print(name,"checks complete",round(time.time()-start),"seconds",flush=True)


if __name__=="__main__":
    main()
