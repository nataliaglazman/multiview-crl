"""usage: run_adni.py PACK_DIR OUT_DIR part     part = real | planted | links | nets
PACK_DIR holds T1.npy FL.npy (people x places, float32), mm.npy (places x 3, left-right LAST, in mm), meta.npz (no IDs): scanner, cov, cov_names, markers, marker_names, main (names of the judged markers), extra, extra_names, measures, group (train / unseen177 / other).
For 'nets': PACK_DIR/nets/*.npy (people x 2 scan types x 16 parcels x numbers, same row order) and PACK_DIR/whole/*.npy (people x 2 x numbers), nets_mm.npy (16 x 3, parcel centres in mm) and nets_mirror.npy (16, number of each parcel's mirror partner, -1 if none).
Prints and saves group results only. No labels are used to learn a code; every person is read by a code learned without them."""
import sys,json,time,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from wbpairs import *
pack,outd,part=sys.argv[1:4]; quick=os.environ.get('QUICK'); t0=time.time(); say=lambda *a:print('%5.0fs'%(time.time()-t0),*a,flush=True); os.makedirs(outd,exist_ok=True)
T1=np.load(pack+'/T1.npy',mmap_mode='r'); FL=np.load(pack+'/FL.npy',mmap_mode='r'); mm=np.load(pack+'/mm.npy'); Z=np.load(pack+'/meta.npz',allow_pickle=False); scanner=Z['scanner'].astype(str); cov=Z['cov'].astype(float); n=len(scanner)
mk=np.stack([normal_scores(y) if len(np.unique(y[np.isfinite(y)]))>12 else y for y in Z['markers'].astype(float).T],1); mn=[str(x) for x in Z['marker_names']]; main=[mn.index(str(x)) for x in Z['main']]
ex=np.stack([normal_scores(y) if len(np.unique(y[np.isfinite(y)]))>12 else y for y in Z['extra'].astype(float).T],1); en=[str(x) for x in Z['extra_names']]
reg,ok=make_parts(mm); assert len(T1)==len(FL)==n and T1.shape[1]==FL.shape[1]==len(mm) and np.isfinite(cov).all()
say('people',n,'places',len(mm),'scanner groups',len(set(scanner)),'pairs of parts',int(ok.sum()//2),'places per part',np.bincount(reg).min(),np.bincount(reg).max()); say('people with each marker',{a:int(np.isfinite(mk[:,j]).sum()) for j,a in enumerate(mn)})
SZ=(4,8,16,32); MM=64; idx=[np.where(reg==q)[0] for q in range(16)]
def scans(add=None):
    """every scan mean 0 and spread 1 over the brain; add = (weights people x parts, picture T1, picture FLAIR)"""
    r=[]
    for S,p in((T1,1),(FL,2)):
        X=spread1(np.asarray(S,np.float32))
        if add is not None: X=spread1(X+add[0][:,reg].astype(np.float32)*(add[p]*X.std(0)).astype(np.float32))
        r.append(X)
    return r
def coder(X,tr,seed): X=[groups_out(S,scanner,tr) for S in X]; return Coder({(s,q):X[s][:,idx[q]] for s in(0,1) for q in range(16)},ok,tr,mmax=MM,whole=64,seed=seed)
def folds(seed): f=np.empty(n,int); f[np.random.default_rng(300+seed).permutation(n)]=np.arange(n)%5; return f
none=np.zeros((n,0))
if part=='real':
    seeds=range(1 if quick else 3); T=[(a,mk[:,j],cov) for j,a in enumerate(mn)]+[(a,ex[:,j],none) for j,a in enumerate(en)]; X=scans(); P={}; Y={}
    rs=np.random.default_rng(5); sh=[]
    for j in main: y=mk[:,j].copy(); o=np.where(np.isfinite(y))[0]; y[o]=y[rs.permutation(o)]; sh.append((mn[j]+' (shuffled)',y,cov))
    T+=sh; nm=[t[0] for t in T]
    for sd in seeds:
        f=folds(sd)
        for fo in range(5):
            tr,te=np.where(f!=fo)[0],np.where(f==fo)[0]; cs=coder(X,tr,sd).codes(SZ,extra=True)
            for k,c in cs.items():
                A=P.setdefault(k,np.full((len(seeds),n,len(T)),np.nan))
                for j,(a,y,cv) in enumerate(T): ry,p=read_new(c,y,cv,tr,te); A[sd,te,j]=p; Y.setdefault((sd,j),np.full(n,np.nan))[te]=ry
            say('seed',sd,'fold',fo)
    B=2000; W=np.vstack([np.ones(n),np.random.default_rng(0).multinomial(n,np.ones(n)/n,size=B)]).astype(float); R={}
    for k,A in P.items():
        r=np.zeros((B+1,len(T)))
        for sd in seeds:
            for j in range(len(T)): y=Y[sd,j]; o=np.isfinite(y); w=W[:,o]; yy=y[o]; e=(yy-A[sd,o,j])**2; sw=w.sum(1); r[:,j]+=(1-(w@e)/(w@(yy*yy)-(w@yy)**2/sw))/len(seeds)
        R[k]=r
    J=lambda r:r[:,main].mean(1); ci=lambda x:[round(float(v),4) for v in(x[0],np.percentile(x[1:],2.5),np.percentile(x[1:],97.5))]; res={'names':nm,'main':[mn[j] for j in main],'n':n,'score':{},'each':{},'lead':{}}
    for k,r in R.items(): res['score'][f'{k[0]}|{k[1]}']=ci(J(r)); res['each'][f'{k[0]}|{k[1]}']=[round(float(x),4) for x in r[0]]
    for z in SZ:
        for k in R:
            if k[1]==z and k[0]!='different parts': res['lead'][f'{k[0]}|{z}']=ci(J(R['different parts',z])-J(R[k]))
    json.dump(res,open(outd+'/real.json','w'))
    for z in SZ+(max(k[1] for k in R),):
        print(f'\n{z} numbers. R2 in new people, mean of',', '.join(res['main']),'[range]; lead of different parts [range] | '+' | '.join(nm))
        for k in sorted([k for k in R if k[1]==z],key=lambda k:-J(R[k])[0]): s=res['score'][f'{k[0]}|{z}']; l=res['lead'].get(f'{k[0]}|{z}'); print(f'{k[0]:58s} {s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}]',(f'lead {l[0]:+.3f} [{l[1]:+.3f}, {l[2]:+.3f}]' if l else ' '*30),'|',' '.join(f'{x:6.3f}' for x in R[k][0]))
if part=='planted':
    from scipy.ndimage import gaussian_filter
    ij=np.round((mm-mm.min(0))/np.array([np.diff(np.unique(mm[:,a])).min() for a in range(3)])).astype(int); shp=ij.max(0)+1; rp=np.random.default_rng(777); res={}
    def pict(): g=gaussian_filter(rp.normal(size=shp),2.)[ij[:,0],ij[:,1],ij[:,2]]; return ((g-g.mean())/g.std()).astype(np.float32)
    z=rp.normal(size=n); z=(z-z.mean())/z.std(); e=rp.normal(size=(n,16)); e=(e-e.mean(0))/e.std(0)
    for v,h in((.005,1.),(.01,1.),(.01,.5),(.02,.5)):
        X=scans(((np.sqrt(h)*z[:,None]+np.sqrt(1-h)*e)*np.sqrt(v),pict(),pict())); f=folds(0); P={}; tw=np.random.default_rng(9).permutation(z)
        for fo in range(5):
            tr,te=np.where(f!=fo)[0],np.where(f==fo)[0]
            for k,c in coder(X,tr,0).codes(SZ).items():
                A=P.setdefault(k,np.full((n,2),np.nan))
                for j,y in enumerate((z,tw)): A[te,j]=read_new(c,y,none,tr,te)[1]
        say(f'made-up effect {100*v} percent, {"even" if h==1 else "uneven"}: R2 with',SZ,'numbers; shuffled with 8')
        for m in sorted({k[0] for k in P}):
            if (m,8) in P: res[f'{v}|{h}|{m}']=[round(float(r2(z,P[m,q][:,0])),3) for q in SZ]+[round(float(r2(tw,P[m,8][:,1])),3)]; print(f'   {m:58s}',res[f'{v}|{h}|{m}'],flush=True)
    json.dump(res,open(outd+'/planted.json','w'))
if part=='links':
    KS=(2,4,8,16,32,64,128); NS=2 if quick else 20; meas=Z['measures'].astype(float); X=scans(); full=np.where(np.isfinite(mk[:,main]).all(1)&(np.isfinite(meas).mean(1)>.9))[0]; H={}; nt=177; say('people with all judged markers and with measures',len(full))
    for sp in range(NS):
        r=np.random.default_rng([77,sp]); te=np.sort(r.permutation(full)[:nt]); tr=np.setdiff1d(np.arange(n),te); C=coder(X,tr,sp); cs=C.codes(KS,fa=(16,)); mt=meas[te]; keep=np.isfinite(mt).all(0); assert keep.sum()>=20; mt=mt[:,keep]; w=np.nan_to_num((meas[tr][:,keep]-np.nanmean(meas[tr][:,keep],0))/np.nanstd(meas[tr][:,keep],0)); V=np.linalg.svd(w,full_matrices=False)[2][0]; wb=((mt-np.nanmean(meas[tr][:,keep],0))/np.nanstd(meas[tr][:,keep],0))@V
        g=lambda x:np.sqrt(.16)*(x-x.mean())/x.std(); made=np.stack([g(mt[:,r.integers(mt.shape[1])]) for _ in range(400)],1)+np.sqrt(.84)*r.normal(size=(nt,400)); whole=g(wb)[:,None]+np.sqrt(.84)*r.normal(size=(nt,400)); nul=r.normal(size=(nt,400)); real=np.stack([normal_scores(mk[te,j]) for j in main],1); no=np.zeros((nt,0))
        for (m,k),c in cs.items():
            if k+cov.shape[1]+2>=nt: continue
            for t,yy,cv in(('one place',made,no),('whole brain',whole,no),('no cause',nul,no),('no cause, covariates out',nul,cov[te]),('real, covariates out',real,cov[te])): pp=link_p(c[te],yy,cv)<.03; H.setdefault((t,m,k),[]).append(pp.astype(float) if t.startswith('real') else pp.mean())
        say('split',sp)
    res={}; ks=sorted({k[2] for k in H})
    for (t,m,k),v in H.items(): res[f'{t}|{m}|{k}']=[round(float(x),4) for x in np.mean(v,0)] if t.startswith('real') else round(float(np.mean(v)),4)
    json.dump(dict(names=[mn[j] for j in main],res=res,by_split={f'{t}|{m}|{k}':[round(float(np.mean(x)),4) for x in v] for (t,m,k),v in H.items()}),open(outd+'/links.json','w'))
    for t in('made-up','real, covariates out'):
        print(f'\nlinks found with {nt} people at 3% false links,',t,', every method at its own best number (picked afterwards)')
        for m in sorted({k[1] for k in H}):
            q=[k for k in ks if (('one place' if t=='made-up' else t),m,k) in H]; val={k:np.mean([np.mean(H[x,m,k]) for x in (('one place','whole brain') if t=='made-up' else (t,))]) for k in q}; b=max(val,key=val.get); print(f'   {m:58s} best {b:3d}: {100*val[b]:.0f}%',(f"one place {100*np.mean(H['one place',m,b]):.0f}, whole brain {100*np.mean(H['whole brain',m,b]):.0f}, no cause {100*np.mean(H['no cause',m,b]):.1f}" if t=='made-up' else dict(zip([mn[j] for j in main],[round(100*float(x)) for x in np.mean(H[t,m,b],0)]))),'| by size',' '.join(f'{k}:{100*val[k]:.0f}' for k in q))
if part=='nets':
    import glob
    KS=(2,4,8,16,32,64,128); gr=Z['group'].astype(str); tr=np.where(gr=='train')[0]; te=np.where((gr=='unseen177')&np.isfinite(mk[:,main]).all(1))[0]; nt=len(te); meas=Z['measures'].astype(float); keep=np.isfinite(meas[te]).all(0); a,b=np.nanmean(meas[tr][:,keep],0),np.nanstd(meas[tr][:,keep],0); mt=(meas[te][:,keep]-a)/b; V=np.linalg.svd(np.nan_to_num((meas[tr][:,keep]-a)/b),full_matrices=False)[2][0]; wb=mt@V; r=np.random.default_rng(456); ND=2000
    g=lambda x:np.sqrt(.16)*(x-x.mean())/x.std(); made=np.stack([g(mt[:,r.integers(mt.shape[1])]) for _ in range(ND)],1)+np.sqrt(.84)*r.normal(size=(nt,ND)); whole=g(wb)[:,None]+np.sqrt(.84)*r.normal(size=(nt,ND)); nul=r.normal(size=(nt,ND)); real=np.stack([normal_scores(mk[te,j]) for j in main],1); no=np.zeros((nt,0)); say('learned on',len(tr),'people, tested on',nt); res={}
    def test(name,cs):
        for (m,k),c in cs.items():
            if k+cov.shape[1]+2>=nt or c.shape[1]<k: continue
            F=lambda y,cv:float((link_p(c[te],y,cv)<.03).mean()); res[f'{name}|{m}|{k}']=dict(one=F(made,no),whole=F(whole,no),none=F(nul,no),real_p=[float(x) for x in link_p(c[te],real,cov[te])])
    X=scans(); C=coder(X,tr,0); test('scans, straight lines',C.codes(KS,fa=(16,))); say('scans')
    ce=np.load(pack+'/nets_mm.npy').astype(float); pa=np.load(pack+'/nets_mirror.npy').astype(int); okn=(np.sqrt(((ce[:,None]-ce[None])**2).sum(2))>60)&(np.arange(16)[None]!=pa[:,None])&(np.arange(16)[:,None]!=pa[None]); say('pairs of parcels',int(okn.sum()//2))
    for f in sorted(glob.glob(pack+'/nets/*.npy')):
        c=np.load(f).astype(np.float32); d=c.shape[3]; vw={(s,q):groups_out(c[:,s,q],scanner,tr) for s in(0,1) for q in range(16)}; Cn=Coder(vw,okn,tr,mmax=min(32,d),whole=64,seed=0); test(os.path.basename(f)[:-4],Cn.codes(KS,extra=True,fa=())); say(os.path.basename(f)[:-4],c.shape)
    for f in sorted(glob.glob(pack+'/whole/*.npy')):
        c=np.load(f).astype(np.float32); vw={(s,0):groups_out(c[:,s],scanner,tr) for s in(0,1)}; Cn=Coder(vw,np.ones((1,1),bool),tr,mmax=min(64,c.shape[2]),whole=64,seed=0); cs={}
        for k in KS:
            cs['autoencoder',k]=Cn.C[:,:k]; cs['autoencoder, equally loud parts',k]=Cn.E[:,:k]; t=Cn.today(k)
            if t is not None: cs["today's match",k]=t
        test(os.path.basename(f)[:-4],cs); say(os.path.basename(f)[:-4],c.shape)
    json.dump(dict(names=[mn[j] for j in main],n=nt,res=res),open(outd+'/nets.json','w'))
    print(f'\nlinks found with {nt} people no network saw, 3% false links; every method at its own best number (picked afterwards; best for the mean of one place and whole brain). real = p of the link beyond age, sex and head size, at that number: ',[mn[j] for j in main])
    for a_ in sorted({tuple(k.split('|')[:2]) for k in res}):
        q={int(k.split('|')[2]):v for k,v in res.items() if tuple(k.split('|')[:2])==a_}; b=max(q,key=lambda k:q[k]['one']+q[k]['whole']); v=q[b]; print(f"   {a_[0][:34]:34s} {a_[1]:56s} {b:3d}: {50*(v['one']+v['whole']):.0f}% | one place {100*v['one']:.0f}, whole brain {100*v['whole']:.0f}, no cause {100*v['none']:.1f} | real",' '.join(f'{x:.3f}' for x in v['real_p']),'| by size',' '.join(f"{k}:{50*(q[k]['one']+q[k]['whole']):.0f}" for k in sorted(q)))
say('done')
