"""Unread share of a whole factor from each saved code: 1 - R2, stage 96's kernel reader (same folds, same grid). Synthetic data only. No effect is estimated here."""
import glob,json,re,warnings,statistics as st
from concurrent.futures import ProcessPoolExecutor
import numpy as np
warnings.filterwarnings('ignore')
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV,KFold,cross_val_predict
F=KFold(5,shuffle=True,random_state=0); G={"alpha":[1e-3,1e-2,1e-1,1.0],"gamma":[0.003,0.01,0.03,0.1,0.3,1.0]}
def z(x):
    x=np.asarray(x,float); s=x.std(0); return (x-x.mean(0))/np.where(s>0,s,1)
def read(x,y):
    x,y=z(x),z(y); p=cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"),G,cv=3),x,y,cv=F)
    return 1-((y-p.reshape(y.shape))**2).mean(0)/y.var(0)
def one(f):
    from threadpoolctl import threadpool_limits
    b=np.load(f,allow_pickle=True); n=json.loads(str(b['meta']))['content_factor_names']; g=re.search(r'fixedpos_(s279s1_|s283h_|s283l_)?abl.*_c(\d+)_.*_s(\d+)\.npz',f)
    with threadpool_limits(limits=1):
        r={v:read(b[k],b['z_content']).tolist() for v,k in(('T1','emb_view1'),('FLAIR','emb_view2'))}
    return dict(bank=(g[1] or 'main_').rstrip('_'),width=int(g[2]),seed=int(g[3]),names=n,**r)
if __name__=='__main__':
    fs=sorted(f for f in glob.glob('bundles/*.npz') if re.search(r'fixedpos_(s279s1_|s283h_|s283l_)?abl_codebatch_predict1_c\d+_20k_a100_s\d+\.npz$',f))
    with ProcessPoolExecutor(12) as p: rows=list(p.map(one,fs))
    json.dump(rows,open('unread.json','w'))
    b=np.load([f for f in fs if 's279s1' in f][0],allow_pickle=True); Z=b['z_content']; n=json.loads(str(b['meta']))['content_factor_names']; j=n.index('sulcal')
    print('sulcal width not predicted by the six other true factors:',round(1-float(read(np.delete(Z,j,1),Z[:,[j]])[0]),3))
    for bank in('main','s279s1'):
        for w in(8,10):
            q=[r for r in rows if r['bank']==bank and r['width']==w]
            for v in('T1','FLAIR'):
                print(bank,w,v,len(q),{k:round(st.mean(1-r[v][i] for r in q),3) for i,k in enumerate(n)}, 'sulcal range',round(min(1-r[v][j] for r in q),2),round(max(1-r[v][j] for r in q),2))
