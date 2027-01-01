import zipfile,struct,ast,sys,json,os
from array import array
def rd(f,k):
    with zipfile.ZipFile(f) as z, z.open(k+'.npy') as h:
        b=h.read(10); n=struct.unpack('<H',b[8:10])[0]; d=ast.literal_eval(h.read(n).decode()); a=array('d'); assert d['descr']=='<f8' and not d['fortran_order']; m=d['shape'][1]; a.frombytes(h.read(8*m)); return d['shape'],list(a)
R=sys.argv[1]; out={}
W={'stage421':[x+s for x in 'nrca' for s in ('42','1','2')],'stage420':[x+s for x in ('a','b','m','s','q','both_m') for s in ('42','1','2')],'stage415':[x+s for x in ('me','se','qe') for s in ('42','1','2')]}
for st,ns in W.items():
  for n in ns:
    g={}
    f=f'{R}/{st}/parts/{n}.npz'
    if os.path.exists(f):
        s,v=rd(f,'side'); assert s[1]==265,s; g['r2']=[1-x for x in v[:253]]; g['own']=[1-x for x in v[253:]]
    f=f'{R}/{st}/bias_run/bias/{n}_0_side.npz'
    if os.path.exists(f):
        for k in ('price','bias','usual','unread'):
            s,v=rd(f,k); assert s[1]==253,s; g[k]=v
    if g: out[st+' '+n]=g
json.dump(out,sys.stdout)
