"""Follow-up D. Run single threaded BLAS, two workers. No network training."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import follow455 as B
import paired455 as A
import bridge455 as C
import combine455 as F

sys.path[:0]=[str(B.ROOT/'stage413'),str(B.ROOT/'stage326'),str(B.ROOT.parent)]
import wide413 as W


def extract():
    pairs={k:B.load_codes(k,'U2') for k in ['C6','C7','AE6','AE7']}
    result={k:v[1] for k,v in pairs.items()}
    for left,right,tag in [('C6','AE6','mixed6'),('C7','AE7','mixed7'),('C6','C7','CC'),('AE6','AE7','AA')]:
        out,unc,teacher=[],[],[]
        for v in range(2):
            (x,p),(y,q)=[(pairs[k][0][v],pairs[k][1][v]) for k in [left,right]]
            maps=F.fit_combined(x,y)
            z=F.transform_combined(maps,p,q)
            t=F.transform_single(F.fit_single(x,y),p)
            (X,P),(Y,Q)=C.transform(x,p),C.transform(y,q)
            joint=np.column_stack([C.scale(X)*P,C.scale(Y)*Q])
            learned=np.column_stack([C.scale(X)*X,C.scale(Y)*Y])
            ref=joint@np.linalg.svd(learned,full_matrices=False)[2][:128].T
            np.testing.assert_allclose(z,ref,atol=1e-10)
            np.testing.assert_allclose(t,C.teach(X,Y,P),atol=1e-10)
            out.append(z)
            unc.append(joint)
            teacher.append(t)
        result[tag]=np.array(out)
        if tag.startswith('mixed'):
            result['wide'+tag[-1]]=np.array(unc)
            result['bridge'+tag[-1]]=np.array(teacher)
    return result


def main():
    with np.load(B.U/'U2_pack1_plain.npz') as d:
        f=np.column_stack((B.norm(d['own'].astype(float)),B.norm(d['z'].astype(float))))
        names=d['names'].tolist()
        own=d['own'].astype(float)
    data=extract()
    noise=np.random.default_rng(4552905).standard_normal((B.BLOCK+A.ALT,len(f)))
    noise-=noise.mean(1,keepdims=True)
    rows,checks=[],[]
    with (A.OUT/'bridge.csv').open() as file:
        original={(r['run'],r['test']):r for r in csv.DictReader(file) if r['bank']=='U2' and r['method']=='both128'}
    for tag in ['mixed6','mixed7','CC','AA']:
        for test in ('sum','maxPC'):
            x=data[tag] if test=='sum' else [np.linalg.svd(B.center(z),full_matrices=False)[0] for z in data[tag]]
            fp,ans=B.score_one(x,noise,f,test=='maxPC')
            checks.append(dict(model=tag,method=test,**dict(zip(A.TESTS,fp))))
            for i,kind in enumerate(A.TESTS):
                for j,g in enumerate(('own','full')):
                    y=ans[:,8*j:8*j+8,i].mean(0)
                    if test=='sum' and tag.startswith('mixed'):
                        assert abs(y.mean()-float(original[tag[-1],kind][g]))<.0001
                    rows.append(dict(model=tag,method=test,test=kind,target=g,avg=y.mean(),**dict(zip(names,y))))
        print('checked power',tag,flush=True)
    A.write('copies.csv',rows)
    A.write('copies_null.csv',checks)
    ref={'C6':(.504,.650,.858,.861),'C7':(.513,.656,.863,.855),
         'AE6':(-.004,.742,.851,.867),'AE7':(-.006,.748,.842,.874)}
    readings=[]
    with ProcessPoolExecutor(2) as pool:
        jobs={(model,i):pool.submit(W.read,(x[i],own)) for model,x in data.items() for i in range(2)}
        for (model,i),job in jobs.items():
            q=np.array(job.result())
            others=np.delete(q,3).mean()
            if model in ref:
                np.testing.assert_allclose([q[3],others],ref[model][i::2],atol=.001)
            readings.append(dict(model=model,scan=A.SCANS[i],avg=q.mean(),other7=others,**dict(zip(names,q))))
            print('checked reading',model,A.SCANS[i],flush=True)
    A.write('readings.csv',readings)


if __name__=='__main__':
    main()
