import sys, numpy as np, ways323 as M
# the made-up world of score376.madeup_cmd, other seeds; one run: base alone, base + noise
w=int(sys.argv[1]); r=np.random.default_rng([3761,w]); n,new,q,u=982,272,28,512
held=np.arange(n)>=n-new; z,e=r.standard_normal((n,40)),r.standard_normal((n,8))
y=z@r.standard_normal((40,q))/40**.5+e@r.standard_normal((8,q))/8**.5+.3*r.standard_normal((n,q))
b=z@r.standard_normal((40,u))/40**.5+r.standard_normal((n,u)); names=[f"made{w}_{j}" for j in range(q)]
f=lambda x:M.estimate(x,y,names,held,3762)[2][:,0].mean(-1)
p,s=f(b),f(np.hstack([b,r.standard_normal((n,u))]))
i=M.WAYS.index(M.GENTLE); print(w,"alone %.4f noise %.4f gain gentle %+.4f usual %+.4f"%(p[i],s[i],p[i]-s[i],p[0]-s[0]),flush=True)
