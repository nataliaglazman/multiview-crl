"""Saved group estimates and controlled association sensitivity. Run in this folder with NumPy."""
import csv
import json
from pathlib import Path

import numpy as np

B = Path(__file__).resolve().parent
OUT = B / 'out'
SCANS = ('T1','FLAIR')
SCORES = ('raw','soft','pc32','soft001','soft1')
TESTS = ('T1','FLAIR','both','minimum','pool')
RHO = (.15,.10,.20)
CAL, NULL, ALT = 12000,12000,4096
MODELS = {
    'C128': ['contrastive128 '+s for s in '678'],
    'AE128': ['strong128 '+s for s in '67'],
    'crossAE128': ['strong128 crossed 6'],
    'PCA128': ['loudest 128 up'],
    'C512': ['alike '+s for s in '678'],
    'random512': ['random '+s for s in '678'],
    'AE512': ['strong 6'],
    'PCA512': ['loudest 512 up'],
    'detail512': ['detail '+s for s in '678'],
    'native512': ['none '+s for s in '67'],
    'true8': ['truth']
}


def write(name, rows):
    with (OUT / name).open('w',newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def real():
    with np.load(B.parent/'stage447/back/now/draws.npz') as z:
        rows = []
        for group in ['all','faint']:
            def get(model):
                x,y,joint,one = [z[f'{model}|{h}|{group}'] for h in (*SCANS,'side','one')]
                np.testing.assert_allclose(.5*(x+y),one,atol=1e-8)
                return {'T1':x,'FLAIR':y,'either_mean':one, 'weaker':np.minimum(x,y),
                        'joined':joint,'gain_vs_mean':joint-one, 'gain_vs_T1':joint-x}
            for a,b in [('n','b'),('o','b'),('t','a'),('o','n')]:
                x,y=get(a),get(b)
                ix=np.random.default_rng(0).integers(0,3,(1000,3))
                for key in x:
                    d=x[key]-y[key]
                    lo,hi=np.percentile(d[ix,np.arange(1,1001)[:,None]].mean(1),[2.5,97.5])
                    if a=='n' and b=='b' and key=='joined':
                        expected=(.0021,-.0040,.0091) if group=='all' else (.0036,-.0049,.0119)
                        np.testing.assert_allclose([d[:,0].mean(),lo,hi],expected,atol=.0001)
                    rows.append(dict(group=group,models=a+'-'+b,metric=key,
                         first=x[key][:,0].mean(),second=y[key][:,0].mean(),
                         gap=d[:,0].mean(),low=lo,high=hi))
    write('anatomy.csv',rows)


def project(x,noise,factors):
    """Squared correlation energy, weighted along the principal axes of each code."""
    x=x.astype(float)
    assert np.isfinite(x).all() and len(x)==len(factors)
    x=x[:,x.std(0)>1e-6]
    x=(x-x.mean(0))/x.std(0)
    u,d,_=np.linalg.svd(x,full_matrices=False)
    n=(d>1e-10*d.max()).sum()
    u,v=u[:,:n], d[:n]**2
    v/=v.sum()
    w=np.stack([v,v/(v+.01),np.arange(n)<32,v/(v+.001),v/(v+.1)],axis=1)
    w/=w.sum(0)
    # Reuse the same noise in every model, factor and scan. Quadratic expansion
    # avoids repeating the expensive projection for each simulated alternative.
    h=noise@u
    g=factors.T@u
    norm=(noise**2).sum(1)
    base=h**2@w
    null=base[:CAL+NULL]/norm[:CAL+NULL,None]
    raw=(noise[:10]@x)**2
    np.testing.assert_allclose(raw.sum(1)/np.sum(x*x)/norm[:10],null[:10,0],rtol=1e-8)
    mix=(h[-ALT:]@(g[:,:,None]*w).transpose(1,0,2).reshape(n,-1)).reshape(ALT,8,len(SCORES))
    gn=(noise[-ALT:]@factors)[:,:,None]
    alt=[]
    for r in RHO:
        a=np.sqrt(1-r*r)
        top=a*a*base[-ALT:,None]+2*r*a*mix+r*r*(g*g@w)[None]
        bottom=a*a*norm[-ALT:,None,None]+2*r*a*gn+r*r*(factors*factors).sum(0)[None,:,None]
        value=top/bottom
        y=a*noise[-1]+r*factors[:,3]
        direct=(((y@u)**2)@w)/(y@y)
        np.testing.assert_allclose(value[-1,3],direct,rtol=1e-8)
        alt.append(value)
    return null,np.stack(alt)


def hits(values,m,s,cuts=None):
    # Last two dimensions index score method and scan, respectively.
    z=(values-m)/s
    stats=np.stack([z[...,0],z[...,1],z.min(-1),z.sum(-1)],axis=-1)
    if cuts is None:
        return np.quantile(stats,.95,axis=0)
    x=stats>cuts
    return np.stack([x[...,0],x[...,1],x[...,0]&x[...,1],x[...,2],x[...,3]],axis=-1)


def read_data():
    codes={}
    which=set(sum(MODELS.values(),[]))
    truth=None
    for i in range(1,5):
        with np.load(B.parent/f'stage418/bends/U2_pack{i}_plain.npz') as z:
            if truth is None:
                truth=z['own'].astype(float)
                labels=z['names'].tolist()
            np.testing.assert_array_equal(z['own'],truth)
            assert labels==z['names'].tolist()
            for k in z.files:
                if k.split('|')[0] in which:
                    assert k not in codes
                    codes[k]=z[k]
    assert truth.shape==(1000,8) and labels[3]=='spot'
    f=(truth-truth.mean(0))/truth.std(0)
    for t in SCANS:
        codes['truth|'+t]=f
    return f,labels,codes


def simulation():
    f,labels,codes=read_data()
    rng=np.random.default_rng(4552901)
    noise=rng.standard_normal((CAL+NULL+ALT,len(f)))
    noise-=noise.mean(1,keepdims=True)
    rows,checks,estimates,decisions=[],[],{},[]
    for model,versions in MODELS.items():
        count=[]
        for key in versions:
            data=[project(codes[key+'|'+scan],noise,f) for scan in SCANS]
            null,alt=(np.stack(q,-1) for q in zip(*data))
            m,s=null[:CAL].mean(0),null[:CAL].std(0)
            cuts=hits(null[:CAL],m,s)
            false=hits(null[CAL:],m,s,cuts).mean(0)
            assert false.max()<=.065 and false[:,[0,1,3,4]].min()>=.035,(model,key,false)
            for i,score in enumerate(SCORES):
                checks.append(dict(model=model,run=key,score=score,**dict(zip(TESTS,false[i]))))
            power=hits(alt,m,s,cuts)
            if model=='true8':
                assert power[0,:,:,0,2].mean()>.85
            count.append(power)
            print('checked',key,flush=True)
        group=np.array(count)
        per=group.mean(2)
        for run,a in [*zip(versions,per),('mean',per.mean(0))]:
            for i,r in enumerate(RHO):
                for j,score in enumerate(SCORES):
                    for t,test in enumerate(TESTS):
                        q=a[i,:,j,t]
                        rows.append(dict(model=model,run=run,r=r,score=score,test=test,
                                         all=q.mean(),other7=np.delete(q,3).mean(),**dict(zip(labels,q))))
        # Mean over fitted runs for each draw, plus each run's mean over draws.
        estimates[model]=(group.mean(0,dtype=np.float32),per)
    write('power.csv',rows)
    write('null.csv',checks)
    for left,right,a,b in [('C128','AE128','raw','raw'),('C128','AE128','soft','soft'),
                            ('C128','C128','soft','raw'),('AE128','AE128','soft','raw'),
                            ('C512','random512','soft','soft'), ('C512','AE512','soft','soft'),
                            ('C128','PCA128','soft','soft'),('C128','crossAE128','soft','soft')]:
        i,j=SCORES.index(a),SCORES.index(b)
        d=estimates[left][0][0,:,:,i,:]-estimates[right][0][0,:,:,j,:]
        runs1,runs2=estimates[left][1][:,0,:,i,:],estimates[right][1][:,0,:,j,:]
        def gap(t):
            x,y=runs1[:,:,t].mean(1),runs2[:,:,t].mean(1)
            return (x-y).min() if left==right else x.min()-y.max()
        diff=d[:,:,2].mean(1,dtype=float)
        se=diff.std(ddof=1)/np.sqrt(ALT)
        others=np.delete(d,3,1)[:,:,2].mean()
        passes=diff.mean()>=.05 and gap(2)>0 and others>=-.02 and d[:,:,3].mean()>0
        decisions.append(dict(first=left+' '+a,second=right+' '+b,gap=diff.mean(),
                              mc_low=diff.mean()-1.96*se,mc_high=diff.mean()+1.96*se,
                              worst_pair=gap(2),other7=others,spot=d[:,3,2].mean(),
                              minimum=d[:,:,3].mean(),pool=d[:,:,4].mean(),passes=bool(passes)))
    write('contrasts.csv',decisions)
    (OUT/'checks.json').write_text(json.dumps(dict(min_marginal=min(min(q[k] for k in ('T1','FLAIR','pool','minimum')) for q in checks),
                              max_null=max(max(q[k] for k in TESTS) for q in checks),
                              n_subjects=len(f),n_runs=sum(map(len,MODELS.values())),n_null=NULL,
                              n_calibration=CAL,n_markers=ALT,checks='passed'),indent=2)+'\n')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    real()
    simulation()
