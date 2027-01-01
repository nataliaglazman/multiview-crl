import sys,glob,json,numpy as np
sys.path.insert(0,'causal/stage184'); import seed_stability as SS
from joblib import Parallel,delayed
C='causal/'; F='ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_'; A='ssl_ae_recon_restail_t104_causal_nofield_fixedpos_'; E='ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0_'
J={}
def add(g,pat,seeds): 
    for s in seeds: J[(g,s)]=C+pat.format(s=s)
add('AE8',A+'c8_20k_a100_s{s}.npz',range(6,16)); add('AE10',A+'c10_20k_a100_s{s}.npz',range(66,76)); add('AE16',A+'c16_20k_a100_s{s}.npz',range(76,81))
add('AE64 60k','stage306/bundles/c64_end_s{s}.npz',range(76,81)); add('AE64 20k','stage306/bundles/c64_20000_s{s}.npz',range(76,81))
add('CON8 recipe',F+'abl_codebatch_predict1_c8_20k_a100_s{s}.npz',range(6,16)); add('CON10 recipe',F+'abl_codebatch_predict1_c10_20k_a100_s{s}.npz',range(66,76)); add('CON10 recipe s36-40',F+'abl_codebatch_predict1_c10_20k_a100_s{s}.npz',range(36,41)); add('CON16 recipe',F+'abl_codebatch_predict1_c16_20k_a100_s{s}.npz',range(76,81))
add('CON8 plain: random, no predict',F+'abl_plain_c8_20k_a100_s{s}.npz',range(6,16))
add('CON8 plain euclid',F+'abl_plain_euc_c8_20k_a100_s{s}.npz',range(6,16))
add('CON10 random, predict',F+'predict1_c10_20k_a100_s{s}.npz',range(36,41))
J[('CON10 random, predict (PC)',42)]=C+F+'predict1_c10_20k.npz'; J[('CON10 random, predict (PC)',2)]=C+F+'predict1_c10_20k_s2.npz'
J[('CON10 random, NO predict',42)]=C+F+'abl_nopredict_c10_20k.npz'; J[('CON10 random, predict, NO shifts',42)]=C+F+'abl_nojitter_predict1_c10_20k.npz'; J[('CON10 random, predict, NO residual',42)]=C+F+'abl_nores_predict1_c10_20k.npz'
add('OTHER ENC con10 scan-only, lookalike, no predict',E+'c10_20k_s{s}.npz',range(66,76))
ref=dict(np.load(J[('AE10',66)])); own=ref['z_own'].astype(float); names=json.loads(str(ref['meta']))['content_factor_names']; folds=SS.fold_list(1000)
def r2(x):
    (y,p),=SS.cross_fit(np.asarray(x,float),[own],folds)
    return {k:(1-((y-p[k])**2).sum(0)/((y-y.mean(0))**2).sum(0)).tolist() for k in p}
def job(k,f):
    d=np.load(f); assert np.array_equal(d['z_own'],ref['z_own']),f
    m=json.loads(str(d['meta'])); assert not m.get('untrained')
    return k,[r2(d['emb_view1']),r2(d['emb_view2'])],m.get('step')
miss=[k for k,f in J.items() if not glob.glob(f)]; print('MISSING',miss)
R=Parallel(6)(delayed(job)(k,f) for k,f in J.items() if k not in miss)
P=dict(np.load('causal/stage306/prior/pca306_codes.npz'))
print(P['report'])
ks=(8,10,16,32,64,128)
PR=Parallel(6)(delayed(lambda n,x:(n,r2(x)))((k,v),P[v][:,:k]) for k in ks for v in('t1','flair'))
json.dump([[list(k),r] for k,r,_ in R],open(sys.argv[1],'w'))
b=names.index('burden') if 'burden' in names else [i for i,n in enumerate(names) if 'burd' in n][0]; print(names)
from itertools import groupby
g={}
for k,r,st in R: g.setdefault(k[0],[]).append((k[1],r,st))
print('BURDEN own part: mean over seeds [min,max]; T1 linear, T1 kernel, FL linear, FL kernel; #seeds kernel>=.40 both')
for n,v in g.items():
    a=np.array([[r[0]['linear'][b],r[0]['kernel'][b],r[1]['linear'][b],r[1]['kernel'][b]] for _,r,_ in v])
    print(f"{n:50s} n={len(v)} steps {sorted({s for *_,s in v})} ",' | '.join(f"{a[:,i].mean():.3f} [{a[:,i].min():.2f},{a[:,i].max():.2f}]" for i in range(4)),'|',int((a[:,[1,3]].min(1)>=.4).sum()))
print('ALL factors kernel mean T1/FL')
for n,v in g.items(): print(f"{n:50s}",' '.join('%s %.2f/%.2f'%(names[i][:8],np.mean([r[0]['kernel'][i] for _,r,_ in v]),np.mean([r[1]['kernel'][i] for _,r,_ in v])) for i in range(7)))
for (k,v),r in PR: print('PC',k,v,'burden linear %.3f kernel %.3f'%(r['linear'][b],r['kernel'][b]),'kernel all',np.round(r['kernel'],2))
