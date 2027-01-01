import sys,json,numpy as np
D313,DF=sys.argv[1:3];F={'Ra':D313+'/read_R1_average.npz','Ab':D313+'/read_P1t_both.npz','Rb':D313+'/read_R1_both.npz','Fa':DF+'/read_F16_average.npz','Fb':DF+'/read_F16_both.npz'}
Z={k:np.load(p) for k,p in F.items()};N=[str(n) for n in Z['Ra']['names']];assert all([str(n) for n in z['names']]==N for z in Z.values());ix={n:i for i,n in enumerate(N)}
rng=np.random.default_rng(0);d=np.arange(1000);J={k:rng.integers(0,3,(1000,3)) for k in F}
M={k:np.median(Z[k]['r2'],0) for k in F};B={k:np.median(np.stack([Z[k]['boot'][J[k][:,i],d] for i in range(3)]),0) for k in F}
P=[('Fa','Ra'),('Fa','Ab'),('Fb','Ra'),('Fb','Ab'),('Fb','Rb'),('Fa','Fb'),('Ra','Ab')]
def row(ids):
    j=[ix[x] for x in ids];o=[round(float(M[k][j].mean()),4) for k in('Fa','Fb','Ra','Rb','Ab')]
    for a,b in P: o+=[round(float(v),4) for v in np.percentile(B[a][:,j].mean(1)-B[b][:,j].mean(1),[2.5,97.5])]
    return o
I='37+96,9,127,30+89;29+88,12+71;61+120,11+70,65+124,53+112,16+75,42+101;1,17+76,18+77;128,2,4,3,5,6;149,154,153,152,155;7,21+80,69,66+125'
C='56+115,55+114,15+74,36+95,39+98,51+110,43+102,45+104,47+106,46+105,25+84;52+111,57+116,31+90,59+118,49+108;58+117,40+99,32+91,13+72,26+85,62+121,24+83,44+103,60+119;35+94,23+82,48+107,38+97;50+109,34+93,54+113,14+73;129+130'
ex=lambda t,x:['ST'+a+x for a in t.split('+')]
o={}
for g,t in enumerate(I.split(';')):
    for r in t.split(','): o[r+'SV']=row(ex(r,'SV'))
    o['inside group %d'%g]=row([a for r in t.split(',') for a in ex(r,'SV')])
for x in('CV','SA','TA'):
    for g,t in enumerate(C.split(';')):
        for r in t.split(','): o[r+x]=row(ex(r,x))
        o['cortex group %d %s'%(g,x)]=row([a for r in t.split(',') for a in ex(r,x)])
    o['all cortex '+x]=row([a for r in C.replace(';',',').split(',') for a in ex(r,x)])
o['all 253']=row(N);o['runs, all 253']=[[round(float(v),4) for v in Z[k]['r2'].mean(1)] for k in('Fa','Fb','Ra','Rb','Ab')]
print('\n'.join(json.dumps(k)+':'+json.dumps(v,separators=(',',':')) for k,v in o.items()));print('lines',len(o))
