import csv,json,statistics as st
from collections import defaultdict
S=json.load(open('stage283_scores.json'))['rows']
E=defaultdict(list)
for r in csv.DictReader(open('stage298_results_codes.csv')):
    E[r['condition'],r['given'],r['bank'],int(r['width']),int(r['seed']),r['view']].append(float(r['error']))
C=defaultdict(list)
for r in csv.DictReader(open('stage298_results_controls.csv')): C[r['condition'],r['arm']].append(float(r['error']))
m=lambda k:st.mean(E[k])
Oon=st.mean(C['on','seven'])-st.mean(C['on','eight']); print('O_on',round(Oon,4))
pts=[]
for b in 'hl':
  for w in (9,11):
    for s in range(6,16):
      for v in ('T1','FLAIR'):
        row=S[f'{b}_c{w}_s{s}']; r2=row[v]['r2'][row['names'].index('spot')]
        repair=(m(('on','0',b,w,s,v))-m(('on','1',b,w,s,v)))-(m(('off','0',b,w,s,v))-m(('off','1',b,w,s,v)))
        pts.append((b,w,s,v,1-r2,repair,m(('on','0',b,w,s,v))))
def fit(p):
    x=[q[4] for q in p]; y=[q[5] for q in p]
    slope=sum(a*b for a,b in zip(x,y))/sum(a*a for a in x)
    mx,my=st.mean(x),st.mean(y); b1=sum((a-mx)*(b-my) for a,b in zip(x,y))/sum((a-mx)**2 for a in x)
    r=st.correlation(x,y); res=[b-Oon*a for a,b in zip(x,y)]
    return round(slope,4),round(b1,4),round(my-b1*mx,4),round(r,3),'mean miss of the rule',round(st.mean(res),4),'largest',round(max(map(abs,res)),4)
print('all 80: slope through 0, slope, intercept, r', *fit(pts))
for b in 'hl':
  for w in (9,11):
    p=[q for q in pts if q[0]==b and q[1]==w]
    print(b,w,'unread share',round(st.mean(q[4] for q in p),3),'bias removed by the true spot',round(st.mean(q[5] for q in p),4),'rule says',round(Oon*st.mean(q[4] for q in p),4))
for w in (9,11):
  for v in ('T1','FLAIR'):
    u=lambda b:st.mean(q[4] for q in pts if q[0]==b and q[1]==w and q[3]==v)
    D=st.mean(m(('on','0','l',w,s,v))-m(('on','0','h',w,s,v))-m(('off','0','l',w,s,v))+m(('off','0','h',w,s,v)) for s in range(6,16))
    print(w,v,'D seen',round(D,4),'rule says',round(Oon*(u('l')-u('h')),4))
