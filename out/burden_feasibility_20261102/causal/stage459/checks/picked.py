# which number of patterns per part does "different parts" pick? no marker is read
import sys,collections; sys.path.insert(0,'.'); from wbpairs import *
P='/data/natalia/stage459_pack/'; mm=np.load(P+'mm.npy'); sc=np.load(P+'meta.npz')['scanner'].astype(str); n=len(sc); reg,ok=make_parts(mm); X=[spread1(np.load(P+f).astype(np.float32)) for f in('T1.npy','FL.npy')]; got=collections.defaultdict(list); al=collections.defaultdict(list)
for fo in range(5):
    f=np.empty(n,int); f[np.random.default_rng(300).permutation(n)]=np.arange(n)%5; tr=np.where(f!=fo)[0]; te=np.where(f==fo)[0]
    Y=[groups_out(S,sc,tr) for S in X]; C=Coder({(s,q):Y[s][:,reg==q] for s in(0,1) for q in range(16)},ok,tr,mmax=64)
    for k in(4,8,16,32):
        m=max((8,16,32,64),key=lambda m:C.agree(m,ok,k,False)); got[k].append(m)
        d=C.parts_code(k,ok); G=np.hstack([C.cat(0,64,False),C.cat(1,64,False)]); g=patterns(kernel(G,tr),tr,k)[0]
        for name,g in(('two steps 64',g),('two steps 8',patterns(kernel(np.hstack([C.cat(0,8,False),C.cat(1,8,False)]),tr),tr,k)[0])):
            q=lambda x:np.linalg.qr(x[te]-x[te].mean(0))[0]; al[k,name].append((np.linalg.svd(q(d).T@q(g))[1]**2).mean())
print('patterns per part picked, five folds',dict(got)); print('shared with (0-1), new people',{k:round(float(np.mean(v)),2) for k,v in al.items()})
