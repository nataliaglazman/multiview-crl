"""PC with sink nodes (prototype): causal-learn 0.1.4.8's pc_alg as our stages call it (Fisher z, stable, uc_sepset
with priority 2, Meek, tiers as background knowledge), except that a sink node never enters a conditioning set.
skeleton() is SkeletonDiscovery.skeleton_discovery's stable path with one line changed (marked)."""
from itertools import combinations

from causallearn.graph.GraphClass import CausalGraph
from causallearn.utils.cit import CIT
from causallearn.utils.PCUtils import Meek, UCSepset
from causallearn.utils.PCUtils.BackgroundKnowledgeOrientUtils import orient_by_background_knowledge
from causallearn.utils.PCUtils.Helper import append_value


def skeleton(data, alpha, indep_test, bk, sinks=()):
    n_var = data.shape[1]
    cg = CausalGraph(n_var)
    cg.set_ind_test(indep_test)
    sinks = set(int(s) for s in sinks)
    depth = -1
    while cg.max_degree() - 1 > depth:
        depth += 1
        edge_removal = []
        for x in range(n_var):
            neigh = cg.neighbors(x)
            if len(neigh) < depth - 1:
                continue
            for y in neigh:
                sepsets = set()
                if bk is not None and (bk.is_forbidden(cg.G.nodes[x], cg.G.nodes[y])
                                       and bk.is_forbidden(cg.G.nodes[y], cg.G.nodes[x])):
                    edge_removal.append((x, y))
                    edge_removal.append((y, x))
                cand = [v for v in neigh if v != y and int(v) not in sinks]  # the change: no sink in a conditioning set
                for S in combinations(cand, depth):
                    p = cg.ci_test(x, y, S)
                    if p > alpha:
                        edge_removal.append((x, y))
                        edge_removal.append((y, x))
                        for s in S:
                            sepsets.add(s)
                if (x, y) in edge_removal or not cg.G.get_edge(cg.G.nodes[x], cg.G.nodes[y]):
                    append_value(cg.sepset, x, y, tuple(sepsets))
                    append_value(cg.sepset, y, x, tuple(sepsets))
        for (x, y) in list(set(edge_removal)):
            edge = cg.G.get_edge(cg.G.nodes[x], cg.G.nodes[y])
            if edge is not None:
                cg.G.remove_edge(edge)
    return cg


def pc_sinks(z, alpha, bk, sinks=()):
    cg = skeleton(z, alpha, CIT(z, "fisherz"), bk, sinks)
    if bk is not None:
        orient_by_background_knowledge(cg, bk)
    cg = UCSepset.uc_sepset(cg, 2, background_knowledge=bk)
    return Meek.meek(cg, background_knowledge=bk)
