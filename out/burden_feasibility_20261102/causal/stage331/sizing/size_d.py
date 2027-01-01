"""How much overlap between the seven measures can the test bear? The measured values' score with 272 people, by how strongly the measures go together."""
import sys, time, warnings; warnings.filterwarnings("ignore")
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "stage331"); sys.path.insert(0, "/Users/nataliaglazman/Desktop/PhD/projects/multiview-crl")
import pc331 as P, pcfast
from size331 import R
def one(job):
    a, seed = job; r = np.random.default_rng([7, seed]); C = np.where(np.eye(7) > 0, 1, np.clip(R * a, -.9, .9)); val, vec = np.linalg.eigh(C); C = (vec * np.maximum(val, .02)) @ vec.T; d = np.sqrt(np.diag(C)); C = C / d / d[:, None]
    m = r.multivariate_normal(np.zeros(7), C, size=982); m = (m - m.mean(0)) / m.std(0); held = np.arange(982) >= 710
    z, truth = P.draw(m, held, range(seed * 1000, seed * 1000 + 200)); w = np.ones((1, 272))
    l = pcfast.skeletons(P.covariances(w, m[held], z), 272); s, hit, extra = P.f1(l, truth)["brain-table"]
    inv = np.linalg.inv(C); return s.mean(), hit.mean(), extra.mean(), np.abs(C - np.eye(7)).max(), (1 - 1 / np.diag(inv)).max()
if __name__ == "__main__":
    with Pool(9) as pool:
        for a in (0, .7, 1, 1.3, 1.5, 1.7):
            g = np.mean(pool.map(one, [(a, s) for s in range(18)]), 0); print(f"overlap x{a}: strongest r {g[3]:.2f}, largest share of a measure that the other six explain {g[4]:.2f}: score {g[0]:.3f}, found {g[1]:.2f} of 2, false {g[2]:.2f}")
