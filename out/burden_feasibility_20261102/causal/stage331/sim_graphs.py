"""One simulated study at a time: the true graph and the graph drawn from each code. Simulated people only, saved codes, nothing trained.
Same graphs as gate 1 of stage 331 (sim331.py), but the links are kept."""
import json, os, sys, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
W = Path(sys.argv[1]); sys.path[:0] = [str(W / "wide/s306/run")]
import score306 as Q
U = Q.U
FILES = {"true factors": None, **{f"contrastive10_s{s}": U.file_of("contrastive", 10, s) for s in range(66, 76)}, **{f"autoencoder10_s{s}": U.file_of("autoencoder", 10, s) for s in range(66, 76)}}


def one(name):
    import eval.causal.tabular_benchmark as TB
    z, adj, own = Q.truth(); keep, decode, seen = TB.score_discovery, TB.decode_factors, []
    def score(values, truth, **how):
        r = keep(values, truth, **how); seen.append((np.array(r["adjacency"], int), np.array(truth, int), r["f1"], r["edge_groups"]["out_of_image"]["f1"])); return r
    TB.score_discovery = score
    if FILES[name] is None: TB.decode_factors = lambda x, z, fit, held, how: z[held]
    try: Q.graph(z if FILES[name] is None else Q.views(FILES[name])["both"], z, adj, own)
    finally: TB.score_discovery, TB.decode_factors = keep, decode
    return name, seen


if __name__ == "__main__":
    got = dict(Parallel(n_jobs=6)(delayed(one)(n) for n in FILES)); names = list(got)
    truth = np.array([s[1] for s in got["true factors"]]); assert all(np.array_equal(truth, [s[1] for s in v]) for v in got.values())
    np.savez_compressed(sys.argv[2], names=names, truth=truth, found=np.array([[s[0] for s in got[n]] for n in names]), f1=np.array([[s[2] for s in got[n]] for n in names]), brain=np.array([[s[3] for s in got[n]] for n in names]))
    f = np.load(sys.argv[2]); old = json.loads(Path(sys.argv[3]).read_text())["each code"]
    print("graphs", f["found"].shape, "scores against gate 1:", max(np.abs(np.array(old[n]) - [f["f1"][i].mean(), f["brain"][i].mean()]).max() for i, n in enumerate(names)))
