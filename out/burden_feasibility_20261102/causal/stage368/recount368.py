import sys,json,pickle,struct,zipfile,ast,io,array,csv,re,math
from statistics import median
SETS=json.loads('''{"names": ["ST101SV", "ST112SV", "ST11SV", "ST120SV", "ST124SV", "ST125SV", "ST127SV", "ST128SV", "ST12SV", "ST16SV", "ST17SV", "ST18SV", "ST1SV", "ST21SV", "ST29SV", "ST2SV", "ST30SV", "ST37SV", "ST3SV", "ST42SV", "ST4SV", "ST53SV", "ST5SV", "ST61SV", "ST65SV", "ST66SV", "ST69SV", "ST6SV", "ST70SV", "ST71SV", "ST75SV", "ST76SV", "ST77SV", "ST7SV", "ST80SV", "ST88SV", "ST89SV", "ST96SV", "ST9SV", "ST147SV", "ST148SV", "ST149SV", "ST150SV", "ST151SV", "ST152SV", "ST153SV", "ST154SV", "ST155SV", "ST102CV", "ST103CV", "ST104CV", "ST105CV", "ST106CV", "ST107CV", "ST108CV", "ST109CV", "ST110CV", "ST111CV", "ST113CV", "ST114CV", "ST115CV", "ST116CV", "ST117CV", "ST118CV", "ST119CV", "ST121CV", "ST129CV", "ST130CV", "ST13CV", "ST14CV", "ST15CV", "ST23CV", "ST24CV", "ST25CV", "ST26CV", "ST31CV", "ST32CV", "ST34CV", "ST35CV", "ST36CV", "ST38CV", "ST39CV", "ST40CV", "ST43CV", "ST44CV", "ST45CV", "ST46CV", "ST47CV", "ST48CV", "ST49CV", "ST50CV", "ST51CV", "ST52CV", "ST54CV", "ST55CV", "ST56CV", "ST57CV", "ST58CV", "ST59CV", "ST60CV", "ST62CV", "ST72CV", "ST73CV", "ST74CV", "ST82CV", "ST83CV", "ST84CV", "ST85CV", "ST90CV", "ST91CV", "ST93CV", "ST94CV", "ST95CV", "ST97CV", "ST98CV", "ST99CV", "ST102TA", "ST103TA", "ST104TA", "ST105TA", "ST106TA", "ST107TA", "ST108TA", "ST109TA", "ST110TA", "ST111TA", "ST113TA", "ST114TA", "ST115TA", "ST116TA", "ST117TA", "ST118TA", "ST119TA", "ST121TA", "ST129TA", "ST130TA", "ST13TA", "ST14TA", "ST15TA", "ST23TA", "ST24TA", "ST25TA", "ST26TA", "ST31TA", "ST32TA", "ST34TA", "ST35TA", "ST36TA", "ST38TA", "ST39TA", "ST40TA", "ST43TA", "ST44TA", "ST45TA", "ST46TA", "ST47TA", "ST48TA", "ST49TA", "ST50TA", "ST51TA", "ST52TA", "ST54TA", "ST55TA", "ST56TA", "ST57TA", "ST58TA", "ST59TA", "ST60TA", "ST62TA", "ST72TA", "ST73TA", "ST74TA", "ST82TA", "ST83TA", "ST84TA", "ST85TA", "ST90TA", "ST91TA", "ST93TA", "ST94TA", "ST95TA", "ST97TA", "ST98TA", "ST99TA", "ST102SA", "ST103SA", "ST104SA", "ST105SA", "ST106SA", "ST107SA", "ST108SA", "ST109SA", "ST110SA", "ST111SA", "ST113SA", "ST114SA", "ST115SA", "ST116SA", "ST117SA", "ST118SA", "ST119SA", "ST121SA", "ST129SA", "ST130SA", "ST13SA", "ST14SA", "ST15SA", "ST23SA", "ST24SA", "ST25SA", "ST26SA", "ST28SA", "ST31SA", "ST32SA", "ST34SA", "ST35SA", "ST36SA", "ST38SA", "ST39SA", "ST40SA", "ST43SA", "ST44SA", "ST45SA", "ST46SA", "ST47SA", "ST48SA", "ST49SA", "ST50SA", "ST51SA", "ST52SA", "ST54SA", "ST55SA", "ST56SA", "ST57SA", "ST58SA", "ST59SA", "ST60SA", "ST62SA", "ST72SA", "ST73SA", "ST74SA", "ST82SA", "ST83SA", "ST84SA", "ST85SA", "ST90SA", "ST91SA", "ST93SA", "ST94SA", "ST95SA", "ST97SA", "ST98SA", "ST99SA"], "whole": [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 53, 54, 55, 56, 57, 59, 60, 61, 62, 63, 65, 66, 67, 68, 70, 71, 72, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 100, 101, 103, 104, 105, 107, 108, 109, 110, 111, 112, 113, 114, 115, 117, 118, 122, 124, 125, 128, 129, 130, 131, 135, 136, 138, 140, 142, 143, 144, 146, 150, 152, 153, 157, 159, 160, 163, 164, 165, 166, 169, 171, 173, 175, 176, 183, 185, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 206, 207, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 240, 241, 244, 245, 246, 247, 248, 249, 250, 251, 252], "own": [3, 4, 6, 7, 10, 11, 12, 13, 15, 16, 17, 24, 27, 30, 31, 32, 33, 34, 36, 37, 38, 39, 41, 42, 43, 44, 45, 46, 47, 129, 143, 163, 164, 211, 216, 233, 249]}''')
names=SETS['names'];M=len(names)
class Arr:
    def __setstate__(s,st):
        s.shape=st[1];s.dt=st[2];s.data=st[4] if isinstance(st[4],bytes) else None
class DT:
    def __init__(s,*a): s.t=a[0]
    def __setstate__(s,st): pass
def rec(*a): return Arr()
def scalar(dt,b): return struct.unpack('<d' if dt.t=='f8' else '<q',b)[0]
class U(pickle.Unpickler):
    def find_class(s,m,n):
        if n=='_reconstruct': return rec
        if n=='ndarray': return Arr
        if n=='dtype': return DT
        if n=='scalar': return scalar
        raise SystemExit('unexpected '+m+'.'+n)
def f8(a): x=array.array('d'); x.frombytes(a.data); return x
def pkl(path):
    r=U(open(path,'rb')).load()['result']
    pt=[f8(r['r2h'][v]['kernel']) for v in ('T1','FLAIR')]
    if not getattr(pkl,'said',0): pkl.said=1; print({k:(list(v) if isinstance(v,dict) else getattr(v,'shape',type(v).__name__)) for k,v in r.items()})
    q=r['boot']
    if isinstance(q,dict): b=[f8(q[v]) for v in ('T1','FLAIR')]; return [(x+y)/2 for x,y in zip(*pt)],(lambda i,c:(b[0][i*506+c]+b[1][i*506+c])/2)
    print(q.shape); raise SystemExit
def npz(path):
    z=zipfile.ZipFile(path)
    def g(n):
        b=z.read(n+'.npy');k=struct.unpack('<H',b[8:10])[0];h=ast.literal_eval(b[10:10+k].decode());return h,b[10+k:]
    h,b=g('ways');w=int(h['descr'][2:]);ways=[b[i*4*w:(i+1)*4*w].decode('utf-32-le').rstrip('\0') for i in range(h['shape'][0])]
    i1,i2=ways.index('T1'),ways.index('FLAIR')
    h,b=g('r2');r=array.array('d');r.frombytes(b)
    h,b=g('boot');q=array.array('f');q.frombytes(b)
    return [(r[i1*506+c]+r[i2*506+c])/2 for c in range(506)],(lambda i,c:(q[(i1*1000+i)*506+c]+q[(i2*1000+i)*506+c])/2)
own=lambda c:c+M
ix=names.index
MT=[n for n in ("ST29SV","ST88SV","ST12SV","ST71SV","ST24CV","ST24TA","ST83CV","ST83TA","ST44CV","ST44TA","ST103CV","ST103TA") if n in names]
H=[ix('ST29SV'),ix('ST88SV')]
Q={'hippo L whole':[H[0]],'hippo R whole':[H[1]],'hippo L+R whole':H,'hippo L own':[own(H[0])],'hippo R own':[own(H[1])],'hippo L+R own':[own(h) for h in H],
 f'medial temporal whole ({len(MT)})':[ix(n) for n in MT],f'medial temporal own ({len(MT)}, not all readable)':[own(ix(n)) for n in MT],
 'all 192 whole':SETS['whole'],'37 own':[own(i) for i in SETS['own']]}
def pct(v,p): v=sorted(v);k=(len(v)-1)*p/100;f=int(k);return v[f]+(v[min(f+1,len(v)-1)]-v[f])*(k-f)
def arm(runs):
    cols=sorted({c for q in Q.values() for c in q})
    pt={c:median(r[0][c] for r in runs) for c in cols}
    bt={c:[median(r[1](i,c) for r in runs) for i in range(1000)] for c in cols}
    return {q:(sum(pt[c] for c in cs)/len(cs),[sum(bt[c][i] for c in cs)/len(cs) for i in range(1000)],[sum(r[0][c] for c in cs)/len(cs) for r in runs]) for q,cs in Q.items()}
def show(t,A,B):
    print('##',t)
    for q in Q:
        a,b=A[q],B[q];d=[x-y for x,y in zip(a[1],b[1])]
        print(f"{q}: {a[0]:.3f} {[round(x,3) for x in a[2]]} - {b[0]:.3f} {[round(x,3) for x in b[2]]} = {a[0]-b[0]:+.3f} [{pct(d,2.5):+.3f}, {pct(d,97.5):+.3f}] sd {(sum((x-sum(d)/1000)**2 for x in d)/999)**.5:.4f}")
P=lambda n:pkl(f'stage330/parts/{n}.pkl'); S=lambda n:pkl(f'stage330/shift/parts/{n}.pkl'); Z=lambda n:npz(f'stage314/parts/{n}.npz')

G=lambda n:pkl(f'stage368/parts/{n}_s42.pkl')
old=arm([G('OLD')])
for n in ('NEW48','NEW20','NEWstop'): show(n+' - OLD',arm([G(n)]),old)
show('OLD at 20,000 - saved F16 at its stops (both ADNI only)',old,arm([P('F16_s42')]))
