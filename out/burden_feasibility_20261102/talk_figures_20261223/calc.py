"""The small calculations the talk figures still need. Saved codes only, nothing is trained.
    python calc.py read|graph|links|bias PROCS
Each part starts by repeating a number that is already saved."""
import os, sys, json, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
D = Path(__file__).resolve().parent; W = Path("/private/tmp/claude-502/s/794991359170/scratchpad/work/rules"); SIM = D / "data/sim"
sys.path[:0] = [str(SIM / "stage307"), str(W / "wide/s306/run")]
import shortcut307 as S, score306 as Q
U = Q.U

FILES = {**{f"contrastive10_s{s}": U.file_of("contrastive", 10, s) for s in range(66, 76)},
         **{f"autoencoder10_s{s}": U.file_of("autoencoder", 10, s) for s in range(66, 76)},
         **{f"whole128_s{s}": U.file_of("second", 128, s) for s in range(166, 171)},
         **{f"regions_s{s}": SIM / f"stage300/codes/er_s{s}.npz" for s in range(166, 171)}}


def both(name):
    d = np.load(FILES[name], allow_pickle=True)
    a, b = (d["emb_view1"], d["emb_view2"]) if "emb_view1" in d.files else d["code_test"]
    return np.column_stack((np.asarray(a, float), np.asarray(b, float)))


def read_one(name):
    z, adj, own = Q.truth(); x = both(name)
    return name, {"whole": S.reader(x, z).tolist(), "own": S.own_parts(x, own)[0]}


def graph_one(name):
    z, adj, own = Q.truth()
    if name == "true factors":
        import eval.causal.tabular_benchmark as TB
        keep = TB.decode_factors; TB.decode_factors = lambda x, z, fit, held, how: z[held]
        try: return name, Q.graph(z, z, adj, own)
        finally: TB.decode_factors = keep
    return name, Q.graph(both(name), z, adj, own)


def links_one(name):
    """graph_one's graphs, with two scores for each: all links, and only the links from the brain to the table (the ones stage 331 can score on ADNI)."""
    import eval.causal.tabular_benchmark as TB
    keep, seen = TB.score_discovery, []
    def score(*a, **k): r = keep(*a, **k); seen.append([r["f1"], r["edge_groups"]["out_of_image"]["f1"]]); return r
    TB.score_discovery = score
    try: graph_one(name)
    finally: TB.score_discovery = keep
    return name, seen


def bias_one(name, ts):
    z, _, _ = Q.truth(); x = both(name); return name, list(ts), [S.error(z, S.SEVEN, t, x) for t in ts]


if __name__ == "__main__":
    what, procs, t0 = sys.argv[1], int(sys.argv[2]), time.time(); out = D / f"data/calc_{what}.json"
    if what == "read":
        old = json.loads((SIM / "stage307/read.json").read_text())["fixed10_s66"]["both"]; new = read_one("contrastive10_s66")[1]
        print("check: whole", np.abs(1 - np.array(old["factor"]) - new["whole"]).max(), "own", np.abs(np.array(old["own"]) - new["own"]).max(), f"{time.time() - t0:.0f} s", flush=True)
        R = dict(Parallel(n_jobs=procs)(delayed(read_one)(n) for n in FILES if n[:4] in ("cont", "auto")))
    elif what == "graph":
        old = json.loads((W / "wide/s306/run/measure_ref.json").read_text())["graph"]["contrastive 10|66"]; new = graph_one("contrastive10_s66")[1]
        print("check:", np.abs(np.array(old) - new).max(), f"{time.time() - t0:.0f} s", flush=True)
        R = dict(Parallel(n_jobs=procs)(delayed(graph_one)(n) for n in ("true factors", *FILES)))
    elif what == "links":
        R = dict(Parallel(n_jobs=procs)(delayed(links_one)(n) for n in ("true factors", *FILES))); g = json.loads((D / "data/calc_graph.json").read_text()); old = json.loads((SIM / "stage331/sim331.json").read_text())["each code"]
        print("check: all links against calc_graph.json", max(np.abs(np.array(R[n])[:, 0] - g[n]).max() for n in R), "| both scores against stage 331", max(np.abs(np.mean(R[n], 0) - old[n]).max() for n in old))
        for c in ("true", "contrastive", "autoencoder", "whole128", "regions"): print(c, np.round(np.mean([np.mean(v, 0) for n, v in R.items() if n.startswith(c)], 0), 3), np.round([np.mean(v, 0)[1] for n, v in R.items() if n.startswith(c)], 3))
    else:
        old = json.loads((SIM / "stage307/effects_seven.json").read_text()); print({k: (list(v)[:3] if isinstance(v, dict) else str(v)[:60]) for k, v in old.items()})
        z = Q.truth()[0]; new = [S.error(z, S.SEVEN, t, both("contrastive10_s66")) for t in range(3)]; print("check:", new, f"{time.time() - t0:.0f} s", flush=True)
        J = [(n, range(a, a + 20)) for n in FILES if n[:4] in ("whol", "regi") for a in range(0, 100, 20)]; R = {}
        for n, ts, e in Parallel(n_jobs=procs)(delayed(bias_one)(*j) for j in J): R.setdefault(n, {}).update(zip(ts, e))
        R = {k: [v[t] for t in range(100)] for k, v in R.items()}
    out.write_text(json.dumps(R)); print(what, len(R), f"{time.time() - t0:.0f} s")
