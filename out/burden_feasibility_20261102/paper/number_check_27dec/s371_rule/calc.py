import json
from pathlib import Path

import numpy as np
H=Path(__file__).resolve().parent
S=H.parents[2]/'causal/stage371'
d=json.load(open(H/'avg.json')); r=json.load(open(S/'out/result.json')); L=json.load(open(S/'measures371.json'))['measures']; N=r['names']; W={m['name']:m['what']+' ('+m['family']+')' for m in L}
print(len(d),{len(v) for v in d.values()})
K='Se T40 F16 R1 R1e Qe P1e ER Rstop W16 Ap PC64'.split()
get=lambda k,h,i:np.array([d[k+' '+h][x][i] for x in N]).T
b=get('Se','T1',0); print('b spread over codes',max(abs(get(k,h,0)-b).max() for k in K for h in('T1','FLAIR','side')),'range b',b.min(),b.max(),'mean',b.mean())
T={};chk=0;old=0
fam=np.array([m['family'] for m in L]); is_old=np.array([m['old'] for m in L]); assert [m['name'] for m in L]==N
for k in K:
  for s in('one','both'):
    f=(lambda i:(get(k,'T1',i)+get(k,'FLAIR',i))/2) if s=='one' else (lambda i:get(k,'side',i))
    un,us,ge=f(1),f(2),f(3)
    sc=s+(' scan' if s=='one' else ' scans')
    chk=max(chk,abs(np.median(ge,0)-r['each'][f'{k}; {sc}; bias']).max(),abs(np.median(1-un,0)-r['each'][f'{k}; {sc}; reading']).max())
    miss=np.median(np.abs(us-b*un)[:,~is_old].mean(1)); chk=max(chk,abs(miss-r['rule'][f'{k}; {sc}']['value']))
    # per-measure: middle run of each quantity
    R=1-np.median(un,0); T[k,s]=dict(R=R,rule=b*(1-R),usual=np.median(us,0),gentle=np.median(ge,0),runs=(us-b*un,ge-b*un))
print('max gap to result.json',chk)
print('\n1 HIPPO');mx={}
for x in('ST29SV','ST88SV'):
  j=N.index(x);print(x,W[x],'b %.3f'%b[j])
  for (k,s),t in T.items():
    print(f"  {k:5s} {s:4s} R2 {t['R'][j]:.3f} rule {t['rule'][j]:.3f} usual {t['usual'][j]:.3f} ({t['usual'][j]-t['rule'][j]:+.3f}) gentle {t['gentle'][j]:.3f} ({t['gentle'][j]-t['rule'][j]:+.3f}) singlerun max usual {t['runs'][0][:,j].max():+.3f} gentle {t['runs'][1][:,j].max():+.3f}")
print('\n2,3')
rows=[]
for (k,s),t in T.items():
  o=[]
  for w in('usual','gentle'):
    e=t[w]-t['rule'];a=abs(e);j=a.argmax()
    o+= [a.mean(),np.percentile(a,95),a.max(),(a>.06).mean(),(e<0).mean(),e.mean(),e.max(),e.min()]
    print(f"{k:5s} {s:4s} {w:6s} mean|e| {a.mean():.4f} p95 {np.percentile(a,95):.3f} max {a.max():.3f} at {N[j]} {W[N[j]]} e {e[j]:+.3f}; >.06 {(a>.06).sum()} ({(a>.06).mean()*100:.1f}%); below {(e<0).sum()} ({(e<0).mean()*100:.1f}%) mean e {e.mean():+.4f}; highest {e.max():+.3f} {W[N[e.argmax()]]}; above+.02 {(e>.02).sum()}")
  rows.append(o)
q=np.array(rows)
for i,w in enumerate(('usual','gentle')):
  print(w,'range over 24:',[f'{x} {q[:,8*i+n].min():.4f}-{q[:,8*i+n].max():.4f}' for n,x in enumerate(('mean','p95','max','>.06','below','signed','highest','lowest'))])
  for s,sl in(('one',slice(0,None,2)),('both',slice(1,None,2))):print('  ',s,[f'{x} {q[sl,8*i+n].min():.4f}-{q[sl,8*i+n].max():.4f}' for n,x in enumerate(('mean','p95','max','>.06','below','signed'))])
print('=====')
for x in('ST29SV','ST88SV'):
  j=N.index(x); u=np.array([t['usual'][j]-t['rule'][j] for t in T.values()]);g=np.array([t['gentle'][j]-t['rule'][j] for t in T.values()])
  print(x,'b %.4f'%b[j],'usual>.02:',(u>.02).sum(),'>.03',(u>.03).sum(),'>.05',(u>.05).sum(),'range',u.min().round(4),u.max().round(4),[k for k,v in zip(T,u) if v<=.02],'gentle',g.min().round(4),g.max().round(4))
for x in('ST29SV','ST88SV'):
  j=N.index(x)
  for k in K: print(k,' | '.join('%.2f, %.3f, %.3f, %.3f'%tuple(T[k,s][q][j] for q in('R','rule','usual','gentle')) for s in('one','both')))
print('\n===== rows quoted in the paper')
u=lambda k,s,w:np.mean([T[k,s][w][N.index(x)] for x in('ST29SV','ST88SV')])
print('hippocampus, left and right averaged, one scan, usual: nothing adjusted %.4f'%np.mean([b[N.index(x)] for x in('ST29SV','ST88SV')]))
for k in('R1e','F16'): print('  %s found %.4f rule %.4f'%(k,u(k,'one','usual'),u(k,'one','rule')))
E={w:{q:t[w]-t['rule'] for q,t in T.items()} for w in('usual','gentle')}
for w in E:
  a={q:abs(e) for q,e in E[w].items()}; q=max(a,key=lambda q:a[q].max())
  print(w,'codes x scans',len(a),'mean abs error %.4f to %.4f;'%(min(x.mean() for x in a.values()),max(x.mean() for x in a.values())),'off by more than .06: at most',max((x>.06).sum() for x in a.values()),'measures; largest %.4f'%a[q].max(),q,W[N[a[q].argmax()]],'; mean signed %.4f to %.4f'%(min(e.mean() for e in E[w].values()),max(e.mean() for e in E[w].values())),'; below the rule: at least',min((e<0).sum() for e in E[w].values()),'of 253')
h=[E['usual'][q][N.index(x)] for q in T for x in('ST29SV','ST88SV')]; print('hippocampus, each side, usual, found minus rule: %+.4f to %+.4f'%(min(h),max(h)))
