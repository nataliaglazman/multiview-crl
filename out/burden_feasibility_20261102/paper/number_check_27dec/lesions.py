"""UC Davis lesion volume predicting FreeSurfer's lesion load, and the share of people with at least 8.6 mL.
Reads the ADNI tables on the cluster and prints group results only. Standard Python, no job:
  ssh aicheadnode 'python3 -' < lesions.py"""
import csv,math,re,ast,struct
A="/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni/"
def ids(p):
    b=open(p,'rb').read(); n=struct.unpack('<H',b[8:10])[0] if b[6]==1 else struct.unpack('<I',b[8:12])[0]; o=10 if b[6]==1 else 12
    h=ast.literal_eval(b[o:o+n].decode()); d=b[o+n:]; m=re.match(r'<U(\d+)',h['descr']); assert m,h
    w=4*int(m.group(1)); return [d[i*w:(i+1)*w].decode('utf-32-le').rstrip('\0') for i in range(h['shape'][0])]
tr=ids(A+'bank_n4_96/train_ids.npy'); he=ids(A+'bank_n4_96/val_ids.npy')+ids(A+'bank_n4_96/test_ids.npy'); print('bank',len(tr),len(he))
name=lambda f:re.sub(r"(_brain_stripped|_brain)?\.nii\.gz$",".nii.gz",f)
rows={r['subject']:r for r in csv.DictReader(open(A+'stage105/anchors.csv'))}; allrows=dict(rows)
for m in csv.DictReader(open(A+'bank_n4_64/manifest.csv')):
    if str(m.get('excluded','0')) not in('0',''): continue
    r=rows.get(m['subject'])
    if r and (name(r['t1_file']),name(r['flair_file']))!=(name(m['t1_file']),name(m['flair_file'])): del rows[m['subject']]
main={s for s,r in rows.items() if r['icv']!='' and r['pair_gap_days']!='' and int(float(r['pair_gap_days']))<=30}
f=open(A+'stage138/freesurfer.csv'); rd=csv.DictReader(f); cols=[c for c in rd.fieldnames if re.fullmatch(r'ST\d+(SV|CV|TA|SA)',c) and c!='ST10CV']
by={}
for r in rd:
    if not str(r.get('FSVER','')).startswith('7'): continue
    i=int(float(r['IMAGEUID']))
    if i not in by or r['RUNDATE']>by[i]['RUNDATE']: by[i]=r
def pos(x):
    try: v=float(x)
    except: return math.nan
    return v if math.isfinite(v) and v>0 else math.nan
fail=lambda r,ns:any(str(r.get(n,'')).strip().lower()=='fail' for n in ns)
raw={}
for s,r in allrows.items():
    u=r.get('fs_imageuid',''); x=by.get(int(float(u))) if u!='' else None
    if x is None or x['PTID']!=s or fail(x,['OVERALLQC']): continue
    icv=pos(x['ST10CV'])
    if math.isnan(icv): continue
    ps=not fail(x,("HIPPOQC","VENTQC","BGQC","CWMQC")); pc=not fail(x,("TEMPQC","FRONTQC","PARQC","INSULAQC","OCCQC"))
    raw[s]=(icv,{c:(pos(x[c]) if (ps if c.endswith('SV') else pc) else math.nan) for c in cols},ps,pc)
on=[s for s in tr if s in main and s in raw]
kept=[]
for fam in ('SV','CV','TA','SA'):
    P=[s for s in on if raw[s][2 if fam=='SV' else 3]]; cs=[c for c in cols if c.endswith(fam)]
    kept+=[c for c in cs if sum(math.isfinite(raw[s][1][c]) for s in P)/len(P)>=.95]
sv=[c for c in kept if c.endswith('SV')]
ok=lambda s,cs:s in main and s in raw and all(math.isfinite(raw[s][1][c]) for c in cs)
svtr=[s for s in tr if ok(s,sv)]
ptr=[s for s in tr if ok(s,kept)]; phe=[s for s in he if ok(s,kept)]; print('kept',len(kept),'people',len(ptr),len(phe),len(ptr)+len(phe))
def line(x,y):
    mx,my=sum(x)/len(x),sum(y)/len(y); b=sum((a-mx)*(c-my) for a,c in zip(x,y))/sum((a-mx)**2 for a in x); return b,my-b*mx
def r2c(x,y):
    mx,my=sum(x)/len(x),sum(y)/len(y); return sum((a-mx)*(c-my) for a,c in zip(x,y))**2/sum((a-mx)**2 for a in x)/sum((c-my)**2 for c in y)
L='ST128SV'; b,a=line([math.log(raw[s][0]) for s in svtr],[math.log1p(raw[s][1][L]) for s in svtr])
fsraw={s:math.log1p(raw[s][1][L]) for s in raw if math.isfinite(raw[s][1][L])}; fsadj={s:fsraw[s]-a-b*math.log(raw[s][0]) for s in fsraw}
ucd={}
for r in csv.DictReader(open(A+'stage173/tables/UCD_WMH_07Dec2026.csv',encoding='utf-8-sig')):
    s=(r.get('PTID')or'').strip(); q=allrows.get(s)
    if q is None or (r.get('STATUS')or'').strip()=='BAD FLAIR': continue
    f=(q.get('flair_image_id')or'').strip().lstrip('I')
    if not f or (r.get('IMAGEUID')or'').strip().lstrip('I')!=f: continue
    try: v=float(r['TOTAL_WMH'])
    except: continue
    if math.isfinite(v) and v>=0: ucd[s]=v
bank=set(tr)|set(he); icv={s:float(allrows[s]['icv']) for s in ucd if allrows[s]['icv']!=''}
fit=[s for s in tr if s in icv]; bu,au=line([icv[s] for s in fit],[math.log(ucd[s]+.1) for s in fit])
ur={s:math.log(ucd[s]+.1) for s in ucd}; ua={s:ur[s]-au-bu*icv[s] for s in icv}
def score(lab,x,y,T,H):
    T=[s for s in T if s in x and s in y]; H=[s for s in H if s in x and s in y]; B,Aa=line([x[s] for s in T],[y[s] for s in T])
    yh=[y[s] for s in H]; m=sum(yh)/len(yh); mt=sum(y[s] for s in T)/len(T)
    print(f"{lab}: train {len(T)} held {len(H)} R2 {1-sum((y[s]-B*x[s]-Aa)**2 for s in H)/sum((v-m)**2 for v in yh):.3f}; r2 held {r2c([x[s] for s in H],yh):.3f}; r2 all {r2c([x[s] for s in T+H],[y[s] for s in T+H]):.3f} n {len(T+H)}")
print('982 people:'); score('UCD log raw -> FS adjusted',ur,fsadj,ptr,phe); score('UCD adj -> FS adj',ua,fsadj,ptr,phe); score('raw logs',ur,fsraw,ptr,phe)
ev=[s for s in tr+he if s in fsraw]; print('everyone with FS lesion in bank',len(ev)); T=[s for s in tr if s in fsraw]; H=[s for s in he if s in fsraw]
score('UCD log raw -> FS adjusted',ur,fsadj,T,H); score('UCD adj -> FS adj',ua,fsadj,T,H); score('raw logs',ur,fsraw,T,H)
def q(lab,v):
    v=sorted(v); n=len(v); k=sum(x>=8.6 for x in v); print(f"{lab}: n {n}; >=8.6 mL {k} = {100*k/n:.1f}%; median {v[n//2]:.2f}; 90th pct {v[int(.9*n)]:.1f}; 95th {v[int(.95*n)]:.1f}")
fm={s:raw[s][1][L]/1000 for s in fsraw}
for lab,P in (('bank',bank),('main scans',bank&main),('982',set(ptr+phe)),('all in table',set(allrows))):
    q('FreeSurfer, '+lab,[fm[s] for s in P if s in fm]); q('UC Davis, '+lab,[ucd[s] for s in P if s in ucd]); q('UC Davis, those with FS too, '+lab,[ucd[s] for s in P if s in ucd and s in fm])
