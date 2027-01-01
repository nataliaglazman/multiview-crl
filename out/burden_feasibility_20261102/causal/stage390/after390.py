"""After the result, no rule: single scans against the joined readings; averaging fitted on new people only. Group numbers only."""
import numpy as np, json
d=np.load("out/read.npz"); S=("42","1","2"); runs=np.random.default_rng(0).integers(3,size=(1000,3)); n=[str(x) for x in d["names"]]
W={m["name"]:m["what"] for m in json.load(open("measures371.json"))["measures"]}
g=lambda k,w,m="plain",h="all": np.array([d[f"r2|{k}|{s}|{m}|{h}|{w}"] for s in S],float)
def q(v): b=[v[r,i+1].mean() for i,r in enumerate(runs)]; return "%+.3f [%+.3f, %+.3f] runs %s"%(v[:,0].mean(),*np.percentile(b,(2.5,97.5)),v[:,0].round(3))
j=n.index("ST128SV")
for k in ("R1","P1t","P1","C512","A512"):
    for w in ("T1","FLAIR","average","side by side","one reader","difference"): print(k,"lesion",w,q(g(k,w)[:,:,j]))
    print(k,"lesion FLAIR - average",q((g(k,"FLAIR")-g(k,"average"))[:,:,j]),"| FLAIR - one reader",q((g(k,"FLAIR")-g(k,"one reader"))[:,:,j]))
for a,b in (("R1","P1t"),("R1","P1"),("C512","A512")):
    for w in ("FLAIR","one reader"): print("lesion lead",a,b,w,q((g(a,w)-g(b,w))[:,:,j]))
for k in ("R1","P1t","C512"):
    for w in ("T1","FLAIR"):
        v=g(k,w)-g(k,"average"); lo=[np.percentile([v[r,i+1,x].mean() for i,r in enumerate(runs)],(2.5,97.5)) for x in range(84)]
        print(k,w,"minus average, all 84:",q(v.mean(2)),"clearly better in",[W[n[x]] for x in range(84) if lo[x][0]>0],"clearly worse in",sum(l[1]<0 for l in lo))
for k in ("R1","P1t"): print(k,"new only: average - side",q((g(k,"average","plain","new only")-g(k,"side by side","plain","new only")).mean(2)))
print("without lesion, lead one reader", q(np.delete(g("R1","one reader")-g("P1t","one reader"),j,2).mean(2)))
