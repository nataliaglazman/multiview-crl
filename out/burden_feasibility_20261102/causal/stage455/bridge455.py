"""A single fixed-width metric learned from paired training codes only. See BRIDGE.md."""
import numpy as np
import paired455 as A
import follow455 as B


def transform(x,test):
    return B.norm(x),(test-x.mean(0))/np.maximum(x.std(0),1e-10)


def ridge(x,y):
    g=x.T@x
    return np.linalg.solve(g+.01*g.trace()*np.eye(len(g)),x.T@y)


def scale(x):
    return 1/np.sqrt(np.linalg.norm(x.T@x))


def teach(x,y,q):
    w=ridge(x,y)
    s=scale(x)
    r=scale(x@w)
    metric=s**2*np.eye(len(w))+r**2*(w@w.T)
    result=q@np.linalg.cholesky(metric)
    # Validate the kernel using the literal concatenation and an independent pair of rows.
    big=np.column_stack((s*q,r*q@w))
    np.testing.assert_allclose(result[:50]@result[-40:].T,big[:50]@big[-40:].T,atol=1e-11)
    assert result.shape==(1000,128)
    return result


def together(train,test):
    x,y=train
    p,q=test
    shuffle=np.random.default_rng(45535).permutation(len(x))
    a,b=x[:1600],y[:1600]
    def score(w):
        return 1-((x[1600:]@w-y[1600:])**2).sum()/(y[1600:]**2).sum()
    actual=score(ridge(a,b))
    placebo=score(ridge(a,b[shuffle[shuffle<1600]]))
    assert actual>placebo,(actual,placebo)
    joint=np.column_stack((scale(x)*x,scale(y)*y))
    new=np.column_stack((scale(x)*p,scale(y)*q))
    axes=np.linalg.svd(joint,full_matrices=False)[2][:128].T
    return {'C':p,'AE':q,'softC':p@B.whitening(x),'softAE':q@B.whitening(y),
            'bridgeC':teach(x,y,p),'bridgeAE':teach(y,x,q),
            'selfC':teach(x,x,p),'shuffleC':teach(x,y[shuffle],p),
            'both256':new,'both128':new@axes},dict(paired=actual,shuffled=placebo)


def main():
    detail,checks,rows,order=[],[],[],[]
    for bank,file,seed in [('U','U_pack1.npz',4552904),('U2','U2_pack1_plain.npz',4552905)]:
        with np.load(B.U/file) as d:
            f=np.column_stack((B.norm(d['own'].astype(float)),B.norm(d['z'].astype(float))))
            names=d['names'].tolist()
        noise=np.random.default_rng(seed).standard_normal((B.BLOCK+A.ALT,len(f)))
        noise-=noise.mean(1,keepdims=True)
        for run in '67':
            nets=[B.load_codes(k+run,bank) for k in ('C','AE')]
            scans=[]
            for v in range(2):
                train,test=zip(*(transform(t[v],z[v]) for t,z in nets))
                methods,gate=together(train,test)
                scans.append(methods)
                order.append(dict(bank=bank,run=run,scan=A.SCANS[v],**gate))
            for tag in scans[0]:
                fp,ans=B.score_one([x[tag] for x in scans],noise,f,False)
                checks.append(dict(bank=bank,run=run,method=tag,**dict(zip(A.TESTS,fp))))
                for j,group in enumerate(('own','full')):
                    for i,test in enumerate(A.TESTS):
                        y=ans[:,8*j:8*j+8,i].mean(0)
                        detail.append(dict(bank=bank,run=run,method=tag,group=group,test=test,
                                           avg=y.mean(),**dict(zip(names,y))))
            print('checked',bank,run,flush=True)
        for tag in scans[0]:
            for test in A.TESTS:
                for run in ['6','7','mean']:
                    def by(group):
                        return np.mean([q['avg'] for q in detail if q['bank']==bank and q['method']==tag
                                       and q['test']==test and (q['run']==run or run=='mean') and q['group']==group])
                    own,full=by('own'),by('full')
                    rows.append(dict(bank=bank,method=tag,test=test,run=run,own=own,full=full,worst=min(own,full)))
    A.write('bridge.csv',rows)
    A.write('bridge_factors.csv',detail)
    A.write('bridge_null.csv',checks)
    A.write('order.csv',order)


if __name__=='__main__':
    main()
