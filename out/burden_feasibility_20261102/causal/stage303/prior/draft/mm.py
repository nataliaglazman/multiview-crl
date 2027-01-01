"""How much more can be told about a round feature from 1 mm voxels than from the same scan averaged to 2 mm, by its size? Equal, independent noise in every 1 mm voxel; best possible reader. Ratio of signal to noise, for noticing it and for telling its size."""
import numpy as np
sub=6; rng=np.random.default_rng(0)
def ball(r,c,n):
    g=(np.arange(n*sub)+.5)/sub; d=(g[:,None,None]-c[0])**2+(g[None,:,None]-c[1])**2+(g[None,None]-c[2])**2
    return (d<=r*r).reshape(n,sub,n,sub,n,sub).mean((1,3,5))
def pool(x): n=x.shape[0]//2; return x.reshape(n,2,n,2,n,2).sum((1,3,5))
print('diameter mm | gain in noticing it | gain in telling its size')
for dia in(1,2,3,4,6,8,12):
    r=dia/2; n=2*int(np.ceil(r+2)); a=[];s=[]
    for _ in range(12):
        c=n/2+rng.uniform(-1,1,3); h=.12; x=ball(r,c,n); y=(ball(r+h,c,n)-ball(max(r-h,.05),c,n))
        a.append((x**2).sum()/((pool(x)**2).sum()/8)); s.append((y**2).sum()/((pool(y)**2).sum()/8))
    print(f"{dia:>4} | x{np.sqrt(np.mean(a)):.2f} | x{np.sqrt(np.mean(s)):.2f}")
print('GB: region 1 mm',round(34**3*6800*2/1e9,2),' whole 1 mm',round(128**3*6800*2/1e9,1),' region voxels / whole 2 mm voxels',round(34**3/64**3,3))
