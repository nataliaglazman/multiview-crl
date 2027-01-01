"""Stage 477: more477_2.measures on real codes with known readings (stage 478, results/answer.json). The codes are made on this PC's card and stay in memory; only group numbers are printed.   python test_more477_2.py"""
import json
import sys
from pathlib import Path

import numpy as np

C = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(C / x) for x in ("stage474", "stage471")]
import look471 as L  # first: it adds the folders of the others
import warm  # second: adni439 brings in a folder with an older module of this name

assert hasattr(warm, "FlatEncoder")
import align474 as M
import torch

sys.path[:0] = [str(C / "stage477")]
import more477_2 as N

torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
known, p, (_, at) = json.loads((C / "stage478/results/answer.json").read_text()), L.people(), L.rows_of()
worst = 0.0
for kind, seed in (("detail", 42), ("one", 1), ("plain", 2)):
    both = np.empty((2, len(at), 512), np.float32)
    for v, view in enumerate(M.VIEWS):
        net, bank = M.network(kind, seed, view).cuda(), np.load(L.L / f"scan_{view}.npy", mmap_mode="r")
        with torch.no_grad():
            for i in range(0, len(at), 16):
                both[v, i:i + 16] = net(torch.from_numpy(np.asarray(bank[at[i:i + 16]], np.float32)).cuda()[:, None]).flatten(1).cpu().numpy()
    got = N.measures(both, p)
    for how in N.HOWS:
        want = known[f"{kind}|"][how][3][(42, 1, 2).index(seed)]
        worst = max(worst, abs(got[how][0, 0] - want))
        print(f"{kind} {seed} {how}: {got[how][0, 0]:.5f}, known {want:.5f}; plain mean {got[how][0, N.GROUPS.index('253, plain mean')]:.5f}", flush=True)
print("TEST PASSES" if worst <= 1e-4 else "TEST FAILS", f"largest distance {worst:.1e}, people {len(at)}")
