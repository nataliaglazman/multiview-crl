"""Stage 455 B. Fixed label-free transformations and independent samples."""
from pathlib import Path
import numpy as np
import paired455 as A

ROOT = Path(__file__).resolve().parent.parent
U = ROOT / "stage418/bends"
V = ROOT / "stage413/codes"
REF = {'C6':('r34_contrastive128_6',20000),'C7':('r34_contrastive128_7',20000),
       'C8':('r34_contrastive128_8',20000),'AE6':('r34_strong128_go1still_6',10000),
       'AE7':('r34x_s7_first',16000),'late6':('r34_strong128_go1still_6',12000),
       'late7':('r34x_s7_go1still',14000)}
KINDS = ('raw','unscaled','trainSoft','shared','unitCCA','shuffle','maxPC','maxCCA')
BLOCK = A.CAL+A.NULL
R = .15


def center(x):
    return x-x.mean(0)


def norm(x):
    return center(x)/np.maximum(x.std(0),1e-10)


def whitening(x):
    v,q=np.linalg.eigh(center(x).T@center(x)/len(x))
    return (q/np.sqrt(np.maximum(v,0)+.01*v.sum()))@q.T


def shared_maps(train,shuffle=False):
    """Only the two parts of the representation-training set enter the maps."""
    a,b=train
    if shuffle:
        rng=np.random.default_rng(45553)
        b=b[np.r_[rng.permutation(1000),1000+rng.permutation(1000)]]
    p,q=a[:1000],b[:1000]
    wp,wq=whitening(p),whitening(q)
    u,_,vt=np.linalg.svd((center(p)@wp).T@(center(q)@wq)/len(p),full_matrices=False)
    maps=[wp@u,wq@vt.T]
    held=[x[1000:]@w for x,w in zip([a,b],maps)]
    scaled=[w/np.maximum(x.std(0),1e-10) for w,x in zip(maps,held)]
    weight=(norm(held[0])*norm(held[1])).mean(0).clip(0,1)
    return np.array(scaled),weight


def load_codes(key,bank):
    fname,k=REF[key]
    with np.load(V/(fname+'_course.npz')) as z:
        train=z[f'train_{k}'].astype(float)
        test=z[f'test_{k}'].astype(float)
    if bank=='U2':
        if key.startswith('AE'):
            number={'AE6':3,'AE7':4}[key]
            net='strong128 '+key[-1]
            with np.load(U/f'U2_train{number}.npz') as d:
                saved=d[net+'|train'].astype(float)
                assert np.corrcoef(saved.ravel(),train.ravel())[0,1]>.999
                train=saved
        else:
            number=1
            net='contrastive128 '+key[-1]
        with np.load(U/f'U2_pack{number}_plain.npz') as d:
            test=np.array([d[net+'|'+t] for t in A.SCANS],dtype=float)
            with np.load(U/'U2_pack1_plain.npz') as check:
                np.testing.assert_array_equal(d['own'],check['own'])
    assert train.shape==(2,2000,128) and test.shape==(2,1000,128)
    assert np.isfinite(train).all() and np.isfinite(test).all()
    return train,test


def make_features(train,test):
    tx=np.array([norm(v) for v in train])
    x=np.array([center(v) for v in test])/np.maximum(train.std(1,keepdims=True),1e-10)
    maps,w=shared_maps(tx)
    shuffled,shuf=shared_maps(tx,True)
    pcs=np.array([np.linalg.svd(center(v),full_matrices=False)[0] for v in test])
    out={'raw':np.array([norm(v) for v in test]), 'unscaled':np.array([center(v) for v in test]),
         'trainSoft':x@np.array([whitening(q) for q in tx]),
         'shared':(x@maps)*w,'unitCCA':x@maps,'shuffle':(x@shuffled)*shuf,
         'maxPC':pcs,'maxCCA':np.array([norm(q) for q in x@maps])}
    validate=(norm(out['unitCCA'][0])*norm(out['unitCCA'][1])).mean(0)
    return out,dict(axes=len(w),positive=int((w>0).sum()),valid_mean=w.mean(),
                    test_weighted=np.average(validate,weights=w**2),
                    test_unit=validate.mean(),permuted_valid=shuf.mean())


def score(x,noise,f,maximum):
    x=x/np.linalg.norm(x)
    h=noise@x
    signal=f.T@x
    combine=lambda a: np.max(a*a,axis=-1) if maximum else (a*a).sum(-1)
    null=combine(h[:BLOCK])/(noise[:BLOCK]**2).sum(1)
    alt=np.empty((A.ALT,f.shape[1]))
    a=np.sqrt(1-R**2)
    cross=noise[BLOCK:]@f
    v=(noise[BLOCK:]**2).sum(1)
    for i,m in enumerate(signal):
        alt[:,i]=combine(a*h[BLOCK:]+R*m)/(a*a*v+2*a*R*cross[:,i]+R**2*(f[:,i]@f[:,i]))
    return null,alt


def score_one(xs,noise,f,maximum):
    null,alt=(np.stack(q,-1) for q in zip(*(score(x,noise,f,maximum) for x in xs)))
    m,s=null[:A.CAL].mean(0),null[:A.CAL].std(0)
    cuts=A.hits(null[:A.CAL],m,s)
    fp=A.hits(null[A.CAL:],m,s,cuts).mean(0)
    assert fp.max()<=.065 and fp[[0,1,3,4]].min()>=.035,fp
    return fp,A.hits(alt,m,s,cuts)


def main():
    rows,checks,stats,cache=[],[],[],{}
    def record(name,bank,method,ans,tests):
        for j,v in enumerate(('own','whole')):
            for i,t in enumerate(tests):
                y=ans[:,8*j:8*j+8,i].mean(0)
                rows.append(dict(bank=bank,code=name,method=method,target=v,test=t,
                                 all=y.mean(),other7=np.delete(y,3).mean(),**dict(zip(names,y))))
    for bank,filename,seed in [('U','U_pack1.npz',4552902),('U2','U2_pack1_plain.npz',4552903)]:
        with np.load(U/filename) as truth:
            f=np.column_stack((norm(truth['own'].astype(float)),norm(truth['z'].astype(float))))
            names=truth['names'].tolist()
        if bank=='U':
            original=f
        else:
            assert np.abs((original*f).mean(0)).max()<.2
        assert names==['brain','ventricle','burden','spot','thickness','temporal','lr','sulcal']
        noise=np.random.default_rng(seed).standard_normal((BLOCK+A.ALT,len(f)))
        noise-=noise.mean(1,keepdims=True)
        for key in REF:
            if bank=='U2' and key.startswith('late'):
                continue
            train,test=load_codes(key,bank)
            out,g=make_features(train,test)
            # A rotation without truncation must leave correlation energy unchanged.
            for x in out['unscaled']:
                _,v,vt=np.linalg.svd(x,full_matrices=False)
                h=noise[:16]@x
                np.testing.assert_allclose((h*h).sum(1),((h@vt.T)**2).sum(1),rtol=1e-9)
            stats.append(dict(bank=bank,code=key,**g))
            for k,x in out.items():
                fp,ans=score_one(x,noise,f,k.startswith('max'))
                checks.append(dict(bank=bank,code=key,method=k,**dict(zip(A.TESTS,fp))))
                record(key,bank,k,ans,A.TESTS)
                if bank=='U':
                    cache[key,k]=ans[:,:,:2]
                else:
                    paired=cache[key,k]&ans[:,:,[1,0]]
                    record(key,'independent',k,paired,('T1_then_FLAIR','FLAIR_then_T1'))
                    record(key,'independent',k,paired.mean(2,keepdims=True),('both',))
            print('checked',bank,key,flush=True)
    A.write('followup.csv',rows)
    A.write('follow_null.csv',checks)
    A.write('held_agreement.csv',stats)
    summary=[]
    for bank in ('U','U2','independent'):
        for method in KINDS:
            for target in ('own','whole'):
                for test in (('both',) if bank=='independent' else ('both','minimum','pool')):
                    group={q['code']:q for q in rows if (q['bank'],q['method'],q['target'],q['test'])==(bank,method,target,test)}
                    mean=lambda model,k: np.mean([v[k] for tag,v in group.items() if tag.startswith(model)])
                    summary.append(dict(sample=bank,method=method,target=target,test=test,
                                        C=mean('C','all'),AE=mean('AE','all'),
                                        lateAE=mean('late','all') if bank=='U' else '',
                                        gap=mean('C','all')-mean('AE','all'),
                                        other7=mean('C','other7')-mean('AE','other7'),
                                        spot=mean('C','spot')-mean('AE','spot')))
    A.write('summary.csv',summary)


if __name__=='__main__':
    main()
