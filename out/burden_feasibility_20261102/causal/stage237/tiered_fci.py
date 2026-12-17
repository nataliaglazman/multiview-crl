"""Tiered FCI (prototype): causal-learn 0.1.4.8's fci, with the tPC rule (a conditioning set holds only nodes in tiers
no later than the pair's later tier) in its two edge-removal steps, the adjacency search (fas) and Possible-D-Sep.
A test whose set breaks the rule answers "dependent", which removes nothing and records no separating set: the same
as never running it. Orientation steps use the plain test."""
import causallearn.search.ConstraintBased.FCI as F
from causallearn.utils.cit import CIT_Base

_fas, _pdsep = F.fas, F.removeByPossibleDsep


class TieredTest(CIT_Base):  # a CIT_Base so fas accepts it; CIT_Base.__init__ is not run, the rest delegates
    def __init__(self, base, tier):
        self.base, self.tier = base, tier

    def __call__(self, x, y, cond=None):
        cond = () if cond is None else tuple(cond)
        top = max(self.tier[int(x)], self.tier[int(y)])
        if any(self.tier[int(v)] > top for v in cond):
            return 0.0
        return self.base(x, y, cond)

    def __getattr__(self, name):
        return getattr(self.base, name)


def fci_tiered(z, alpha, bk, tier, capture=None):
    def fas(data, nodes, independence_test_method, *a, **k):
        out = _fas(data, nodes, TieredTest(independence_test_method, tier), *a, **k)
        if capture is not None:
            g = out[0].graph
            capture["fas"] = {frozenset((i, j)) for i in range(len(nodes)) for j in range(i + 1, len(nodes)) if g[i, j]}
        return out

    def pdsep(graph, independence_test_method, alpha_, sep_sets):
        return _pdsep(graph, TieredTest(independence_test_method, tier), alpha_, sep_sets)

    F.fas, F.removeByPossibleDsep = fas, pdsep
    try:
        g, _ = F.fci(z, "fisherz", alpha, background_knowledge=bk, show_progress=False, verbose=False)
    finally:
        F.fas, F.removeByPossibleDsep = _fas, _pdsep
    return g
