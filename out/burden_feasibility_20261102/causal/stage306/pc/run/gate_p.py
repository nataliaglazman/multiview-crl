import json,numpy as np,sklearn,scipy
from score306 import U,B,truth,views
z,adj,own=truth(); old=json.loads((U.H/"u2_1000.json").read_text())
print("sklearn",sklearn.__version__,"numpy",np.__version__,"scipy",scipy.__version__)
for c,kind in ((("contrastive",10,70),"tuned"),(("contrastive",10,70),"fixed"),(("second",128,167),"fixed"),(("second",128,167),"tuned")):
    B.learner(kind); d=np.array(B.errors(z,adj,own,views(U.file_of(*c))["both"],range(10,30),[np.arange(len(z))]))-old[f"{c[0]}{c[1]}_s{c[2]} / {kind}"]
    print(c,kind,"largest %.1e mean %+.1e"%(abs(d).max(),d.mean()),"studies over 1e-4:",int((abs(d)>1e-4).sum()),"of 20")
