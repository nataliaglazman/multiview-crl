import json,sys
L=lambda f:[json.loads("["+l.strip().replace('":','",',1)+"]") for l in open(f) if l[0]=='"']
o,n=dict(L(sys.argv[1])),L(sys.argv[2]);r=[]
for k,v in n:
    a=o[k]
    r.append((k,v+a if k[:4]=="runs" else [v[0]]+a[:4]+v[1:5]+a[4:10]+v[5:7]+a[10:12]))
print('\n'.join(json.dumps(k)+':'+json.dumps(v,separators=(',',':')) for k,v in r));print('lines',len(r))
