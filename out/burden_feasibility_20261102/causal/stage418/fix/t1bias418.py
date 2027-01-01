"""Stage 418: the bias of stage 415's three networks from T1 alone, as stage 415 computed it (its blocks me42, me1, me2 begin with m, which read384.joined takes for a set with one scan type). For the corrected check only.
  python t1bias418.py O --jobs J"""
import argparse
import os
from pathlib import Path

import levels_real418 as J
import read384 as Q


def one(O, name):
    os.sched_setaffinity(0, range(os.cpu_count()))
    Q.ARMS[name] = [[name]]
    Q.bias_part(O, name, 0, "T1")


if __name__ == "__main__":
    import t1bias418 as me
    from joblib import Parallel, delayed

    q = argparse.ArgumentParser()
    q.add_argument("o", type=Path)
    q.add_argument("--jobs", type=int, default=3)
    a = q.parse_args()
    Parallel(n_jobs=a.jobs)(delayed(me.one)(a.o, f"w{s}") for s in J.SEEDS)
    print("T1 BIAS", len(J.SEEDS), flush=True)
