"""Stage 331, gate 1: on the simulation's saved codes the scorer repeats the graph scores behind the talk figures, and the fast PC finds causal-learn's links.
Also gives the simulation's score over the links that count here (out of the brain, to the table). Simulated people only. Runs on the Mac.
    python sim331.py WORK SAVED.json OUT.json PROCS       WORK: the folder of the simulation's codes and scorers that talk_figures_20261223/calc.py uses"""
import json, os, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
import pc331 as P
W = Path(sys.argv[1]); sys.path[:0] = [str(W / "wide/s306/run")]
import score306 as Q
U = Q.U
FILES = {"true factors": None, **{f"contrastive10_s{s}": U.file_of("contrastive", 10, s) for s in range(66, 76)}, **{f"autoencoder10_s{s}": U.file_of("autoencoder", 10, s) for s in range(66, 76)}}


def one(name):
    """The scores that score306.graph makes, with every graph drawn a second time by the fast PC: [score of all links, brain-to-table score out of the brain, links differ]."""
    import eval.causal.tabular_benchmark as TB
    z, adj, own = Q.truth(); keep, decode, seen = TB.score_discovery, TB.decode_factors, []

    def score(values, truth, **how):
        r = keep(values, truth, **how); fast = P.skeletons(np.cov(values.T, bias=True)[None], len(values), how["alpha"])[0]
        seen.append([r["f1"], r["edge_groups"]["out_of_image"]["f1"], int((fast != np.array(r["adjacency"], bool)).sum())]); return r

    TB.score_discovery = score
    if FILES[name] is None: TB.decode_factors = lambda x, z, fit, held, how: z[held]
    try: Q.graph(z if FILES[name] is None else Q.views(FILES[name])["both"], z, adj, own)
    finally: TB.score_discovery, TB.decode_factors = keep, decode
    return name, seen


if __name__ == "__main__":
    t0, saved = time.time(), json.loads(Path(sys.argv[2]).read_text()); got = dict(Parallel(n_jobs=int(sys.argv[4]))(delayed(one)(n) for n in FILES))
    a = {n: np.array(v) for n, v in got.items()}; gap = max(np.abs(v[:, 0] - saved[n]).max() for n, v in a.items()); links = int(sum(v[:, 2].sum() for v in a.values()))
    group = lambda c: [v for n, v in a.items() if n.startswith(c)]; means = {c: [float(np.mean([v[:, k].mean() for v in group(c)])) for k in (0, 1)] for c in ("true factors", "contrastive10", "autoencoder10")}
    Path(sys.argv[3]).write_text(json.dumps({"codes": len(a), "graphs": sum(map(len, a.values())), "largest difference from the saved scores": float(gap), "links that differ, fast against causal-learn": links,
                                             "mean score [all links, brain to table]": means, "each code": {n: v[:, :2].mean(0).tolist() for n, v in a.items()}}, indent=1))
    print(f"GATE 1: {len(a)} saved codes, {sum(map(len, a.values()))} graphs: scores within {gap:.1e} of the saved ones, {links} links differ between the fast PC and causal-learn: {'passes' if gap <= 1e-9 and links == 0 else 'FAILS'}")
    print("simulation, mean score [all links, brain to table]:", {k: [round(x, 3) for x in v] for k, v in means.items()}, f"{time.time() - t0:.0f} s")
