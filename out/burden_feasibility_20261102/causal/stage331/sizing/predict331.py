"""What the saved reads of the seven measures predict for the graph score, on made-up people."""
import time
import numpy as np
import size331 as Z
from size331 import *
Z.READ.clear()
Z.READ.update({"con": [.535,.868,.645,.441,.259,.433,.269], "ae": [.522,.867,.585,.367,.191,.388,.340], "reg": [.52,.83,.675,.476,.18,.495,.355],
               "con1": [.587,.863,.544,.443,.280,.423,.303], "ae1": [.473,.845,.381,.340,.166,.377,.267], "reg1": [.57,.825,.647,.478,.201,.485,.389]})
Z.SIG.clear(); Z.SIG.update({k: sigma_for(v)[0] for k, v in Z.READ.items()})
if __name__ == "__main__":
    t = time.time(); codes = ["con|a", "ae|a", "reg|a", "con1|a", "ae1|a", "reg1|a"]
    got = run(codes, 30, S=400, K=30, procs=10)
    print("time", round(time.time() - t))
    g = lambda c, key: np.array([[w[f"{c}|{s}"][key][0] for s in range(3)] for w in got])
    for c in codes:
        print(f"{c:7s} score {g(c, 'brain-table').mean():.3f} (SD over worlds {g(c, 'brain-table').mean(1).std():.3f})  found {g(c, 'brain-table tp').mean():.2f} false {g(c, 'brain-table fp').mean():.2f}  reads", np.round(np.mean([w[f'{c}|{s}']['r2'] for w in got for s in range(3)], 0), 2))
    print("true", round(np.mean([w['true']['brain-table'][0] for w in got]), 3), "useless", round(np.mean([w['useless']['brain-table'][0] for w in got]), 3))
    for a, b in (("con|a", "ae|a"), ("reg|a", "con|a"), ("con1|a", "ae1|a"), ("reg1|a", "con1|a")):
        A, B = (np.array([[w[f"{c}|{s}"]["brain-table"] for s in range(3)] for w in got]) for c in (a, b)); d = A.mean(1) - B.mean(1); sd = 2 * d[:, 1:].std(1)
        nine = (A[:, :, None, 0] - B[:, None, :, 0]).min((1, 2)) > 0
        print(f"{a} - {b}: gap {d[:, 0].mean():+.3f} (SD over worlds {d[:, 0].std():.3f}), called better in {np.mean((d[:, 0] >= .05) & (d[:, 0] - 1.96 * sd > 0) & nine):.2f}")
