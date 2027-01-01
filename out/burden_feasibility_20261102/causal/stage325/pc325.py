"""Stage 325: would the PC algorithm itself (causal-learn) give the same links? Its search is run on the p values the job saved; no new tests.

    python pc325.py score.json | tee pc.txt

PC tries sets of a node's current neighbours, small ones first, and drops a link at the first p above the cutoff. graph325.py tried every set.
Cognition is a result: a set that holds it may not explain a link (its p is given as 0), in both.
"""
import json
import sys
from itertools import combinations

import numpy as np
from causallearn.utils.PCUtils.SkeletonDiscovery import skeleton_discovery

NAMES = ("APOE4", "amyloid PET", "Ab42/40", "p-tau217", "tau PET", "NfL", "GFAP", "the brain", "cognition")
BRAIN, COG = 7, 8


class Saved:
    """causal-learn's interface to a conditional independence test, answered from score.json."""

    method = "saved"

    def __init__(self, network):
        self.code = np.array(network["p"], dtype=float)
        self.pairs = {tuple(map(int, k.split())): np.array(t, dtype=float) for k, t in network["pairs"].items()}
        self.asked = 0

    def __call__(self, x, y, s=()):
        a, b, s = min(x, y), max(x, y), {int(j) for j in s or ()}
        if COG in s:
            return 0.0
        self.asked += 1
        bits = sum(1 << j for j in s if j < BRAIN)
        p = self.code[a, bits] if b == BRAIN else self.code[BRAIN, bits] if a == BRAIN else self.pairs[a, b][int(BRAIN in s), bits]
        assert not np.isnan(p), (x, y, s)
        return p


def every_set(test, a, b):
    others = [j for j in range(COG) if j not in (a, b)]
    return max(test(a, b, s) for k in range(len(others) + 1) for s in combinations(others, k))


def main(source):
    networks, kept = json.load(open(source))["variants"]["T1"], {}
    for cutoff in (0.01, 0.05):
        for network in networks:
            test = Saved(network)
            for ends, (alone, largest, _) in network["links"].items():  # the saved tests are read rightly: they give back the report
                a, b = map(int, ends.split())
                assert abs(test(a, b) / alone - 1) < 2e-3 and abs(every_set(test, a, b) / largest - 1) < 2e-3, ends
            test.asked = 0
            graph = skeleton_discovery(np.zeros((9, 9)), cutoff, test, stable=True, show_progress=False).G.graph
            pc = {(a, b) for a, b in combinations(range(9), 2) if graph[a, b] or graph[b, a]}
            mine = {tuple(map(int, k.split())) for k, t in network["links"].items() if t[1] < cutoff}
            assert mine <= pc, "PC tries fewer sets, so it cannot drop a link that every set leaves"
            kept.setdefault(cutoff, []).append((mine, pc))
            print(f"cutoff {cutoff}, network {network['network']}: every set keeps {len(mine)} links, PC {len(pc)} of 36 ({test.asked} tests asked); only PC: {[' - '.join(NAMES[j] for j in e) for e in sorted(pc - mine)]}")
    for cutoff, runs in kept.items():
        for which, what in enumerate(("every set", "PC")):
            two = [e for e in combinations(range(9), 2) if sum(e in run[which] for run in runs) >= 2]
            print(f"cutoff {cutoff}, {what}, in at least 2 of 3 networks: to the brain {[NAMES[a if b == BRAIN else b] for a, b in two if BRAIN in (a, b)]}; other links {[' - '.join(NAMES[j] for j in e) for e in two if BRAIN not in e]}")


if __name__ == "__main__":
    main(sys.argv[1])
