import csv,json,numpy as np
from collections import defaultdict
rows={(r['bank'],r['width'],r['seed']):r for r in json.load(open('unread.json'))}
E=defaultdict(dict)
for r in csv.DictReader(open('stage298_results_codes.csv')):
    E[r['condition'],r['given'],r['bank'],int(r['width']),int(r['seed']),r['view']][int(r['task'])]=float(r['error'])
E={k:np.array([v[t] for t in range(100)]) for k,v in E.items()}
C=defaultdict(dict)
for r in csv.DictReader(open('stage298_results_controls.csv')): C[r['condition'],r['arm']][int(r['task'])]=float(r['error'])
C={k:np.array([v[t] for t in range(100)]) for k,v in C.items()}
O=(C['on','seven']-C['on','eight'])-(C['off','seven']-C['off','eight'])
print('price per unread share (spot unlinked, U=1):',O.mean().round(4))
rng=np.random.default_rng(1); B=4000
TW=np.array([np.bincount(rng.integers(100,size=100),minlength=100) for _ in range(B)])/100
RW=np.array([np.bincount(rng.integers(10,size=10),minlength=10) for _ in range(B)])/10
def U(b,w,s,v,f): r=rows['s283'+b,w,s]; return 1-r[v][r['names'].index(f)]
for w in (9,11):
  for v in('T1','FLAIR'):
    for b in 'hl':
        X=np.array([(E['on','0',b,w,s,v]-E['on','1',b,w,s,v])-(E['off','0',b,w,s,v]-E['off','1',b,w,s,v]) for s in range(6,16)])
        u=np.array([U(b,w,s,v,'spot') for s in range(6,16)])
        d=X.mean()-O.mean()*u.mean(); dr=((RW@X)*TW).sum(1)-(TW@O)*(RW@u)
        c=((RW@X)*TW).sum(1)
        print(b,w,v,f"unread {u.mean():.3f}  removed {X.mean():.4f} [{np.percentile(c,2.5):.4f},{np.percentile(c,97.5):.4f}]  minus rule {d:+.4f} [{np.percentile(dr,2.5):+.4f},{np.percentile(dr,97.5):+.4f}]")
# the wider rule: a code's whole bias against everything it fails to read
N=rows['s283h',9,6]['names']; P=[]
for b in 'hl':
  for w in(9,11):
    for s in range(6,16):
      for v in('T1','FLAIR'):
        t=sum(U(b,w,s,v,f) for f in N); o=t-U(b,w,s,v,'spot')
        P.append((t,E['on','0',b,w,s,v].mean(),b)); P.append((o,E['off','0',b,w,s,v].mean(),b+'off'))
P0=np.array([(p[0],p[1]) for p in P]); s,i=np.polyfit(P0[:,0],P0[:,1],1); print('whole bias against total unread share, 160 points: slope',s.round(4),'intercept',i.round(4),'r',np.corrcoef(P0.T)[0,1].round(3))
for g in('h','l','hoff','loff'):
    q=np.array([(p[0],p[1]) for p in P if p[2]==g]); print(g,'mean unread total',q[:,0].mean().round(3),'mean bias',q[:,1].mean().round(4),'r within',np.corrcoef(q.T)[0,1].round(2))
