from cal2 import *
from joblib import Parallel, delayed
base = dict(ka=60, kb=240, ra=(.97, .5), rb=(.95, .05), pa=.7, pb=.4, bN=.2, nN=.25, bP=1., nP=.3)
C = {"rb .8-.3": dict(rb=(.8, .3), ra=(.95, .4), nP=.1, nN=.1), "rb .7-.45": dict(rb=(.7, .45), ra=(.95, .4), nP=.1, nN=.1)}
for s in Parallel(n_jobs=2, return_as="generator_unordered")(delayed(go)(k, base | v) for k, v in C.items()):
    print(s, flush=True)
