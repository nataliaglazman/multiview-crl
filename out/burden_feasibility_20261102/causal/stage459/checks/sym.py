import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
P='/data/natalia/stage459_pack/'
mm=np.load(P+'mm.npy'); ijk=np.round(mm[:,[2,0,1]]/3+31.5).astype(int)
for n in('T1','FL'):
    m=np.load(P+n+'.npy',mmap_mode='r').mean(0)
    v=np.zeros((64,)*3); k=np.zeros((64,)*3); v[tuple(ijk.T)]=m; k[tuple(ijk.T)]=1
    print(n,'mean by group-average scan; mirror plane shifted (mm): r')
    for d in(-2,-1.5,-1,-.5,0,.5,1,1.5,2):
        c=np.stack([2*(31.5+d/3)-ijk[:,0],ijk[:,1],ijk[:,2]]).astype(float)
        w=map_coordinates(v,c,order=1); on=map_coordinates(k,c,order=1)>.999
        inner=on&(np.abs(ijk[:,0]-31.5)>0)
        print('  %+.1f  %.3f (n=%d)'%(d,np.corrcoef(m[on],w[on])[0,1],on.sum()))
print('left/right places',int((mm[:,2]<0).sum()),int((mm[:,2]>0).sum()),'median',np.median(mm[:,2]))
