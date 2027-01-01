import sys,json,time,numpy as np,torch
sys.path[:0]=['causal/stage123']; import ae_bank as AB, warm
from torch import nn
root='out/burden_feasibility_20261102/'; dev='cuda'; B=root+'bank_causal_nofield_fixedpos'
A=root+'runs/ssl_ae_recon_restail_t104_causal_nofield_fixedpos_'
banks={s:warm.Bank(B,s,'t1_04',residual=True) for s in('val','test')}
for w,st,seeds in((10,20,range(66,76)),(16,20,range(76,81)),(64,60,range(76,81))):
    rows=[]
    for s in seeds:
        d=f'{A}c{w}_{st}k_a100_s{s}'; ck=torch.load(d+'/model.pt',map_location='cpu',weights_only=False)
        _,m,p=AB.build(B,w,s); D=nn.ModuleList([AB.Decoder(w) for _ in range(2)])
        m.load_state_dict(ck['model']);p.load_state_dict(ck['pool']);D.load_state_dict(ck['decoders']); m,p,D=m.to(dev),p.to(dev),D.to(dev)
        v=AB.validation(m,p,D,banks['val'],w,dev); t=AB.validation(m,p,D,banks['test'],w,dev); r=json.load(open(d+'/report.json'))['history'][-1]['loss']
        rows.append([*v,*t]); print('AE',w,s,'step',ck['step'],'val',np.round(np.array(v)*1e4,2),'saved',round(r['t1']*1e4,2),round(r['flair']*1e4,2),'test',np.round(np.array(t)*1e4,2),flush=True)
    print('AE',w,'MEAN val T1/FL test T1/FL',np.round(np.mean(rows,0)*1e4,2),flush=True)
torch.cuda.empty_cache()
# principal components, as stage 306's pca306_pc.py, scored on validation and test people
for v in('t1_04','flair'):
    a={s:np.load(f'{B}/{s}_{v}.npy',mmap_mode='r') for s in('train','val','test')}; n=len(a['train']); mask=np.zeros(64**3)
    for i in range(0,n,250): mask+=(np.asarray(a['train'][i:i+250]).reshape(-1,64**3)!=0).sum(0)
    keep=np.flatnonzero(mask>0); w=np.sqrt(mask[keep]/n+.1).astype(np.float32)
    X=np.concatenate([np.asarray(a['train'][i:i+250]).reshape(-1,64**3)[:,keep].astype(np.float32) for i in range(0,n,250)])
    mu=X.mean(0); X-=mu; X*=w; Xt=torch.from_numpy(X); G=torch.zeros(n,n,dtype=torch.float64)
    G=torch.zeros(n,n,dtype=torch.float64,device=dev)
    for j in range(0,X.shape[1],20000): c=Xt[:,j:j+20000].to(dev).double(); G+=c@c.T
    ev,U=torch.linalg.eigh(G); ev=ev.flip(0)[:64].cpu().numpy(); U=U.flip(1)[:,:64].cpu().numpy(); V=X.T@(U/np.sqrt(ev)).astype(np.float32); del X,Xt
    off=np.ones(64**3,bool); off[keep]=False
    for s in('val','test'):
        out={k:[] for k in(0,8,10,16,32,64)}
        for i in range(0,len(a[s]),200):
            Y=np.asarray(a[s][i:i+200]).reshape(-1,64**3).astype(np.float32); wt=(Y!=0)+.1; tot=wt.sum(1); o=((Y[:,off]**2)*wt[:,off]).sum(1); Z=Y[:,keep]; C=((Z-mu)*w)@V
            for k in out: e=Z-mu-((C[:,:k]@V[:,:k].T)/w if k else 0); out[k]+=(((e**2*wt[:,keep]).sum(1)+o)/tot).tolist()
        print('PC',v,s,{k:round(float(np.mean(x))*1e4,2) for k,x in out.items()},len(out[0]),flush=True)
