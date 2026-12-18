"""Stage 263 (rules in causal/stage263/NOTES.md, written 18 Dec 13:00, before any code or result): as one block node in
stage 237's graph b, does E512's code link to the disease nodes more often than its untrained twin's?

The graph: stage 237's graph b (age, sex, APOE4; the biomarkers with the two tau PET measures merged; the composite
cognition node; stage 225 A1's 303 subjects; stage 232's 100 80% subsamples per seed) with its 32 box nodes replaced by
one node, "image": an arm's T1 code cut to its top 20 principal components (stage 222's seed_stability.reduce, fitted on
the bank's training subjects). causal-learn's pc (stable, uc_rule 0, uc_priority 2, alpha .01) with stage 237's tiers;
one test object (BlockTest) serves every test PC makes, plugged into PC's test factory as stage 115b did: causal-learn's
Fisher z when both sides are one column (the image's columns counted when it is conditioned on), stage 115b's
partial canonical-correlation test (block_graph.linear_p) when a side has more. Arms E512 (stage 251's exports) and
U512 (its untrained twin, stage 251's exports_untrained), seeds 42, 1, 2.

Rule R263 (stage 115b's B2, its "adds" line lowered from 1.0 to .5 after the noise check, before any ADNI result): per
seed, delta = sum over the disease nodes of f(E512) - f(U512), f the share of subsamples in which the image is adjacent
to the node; >= .5 in all three seeds "training adds links", < .5 in two or more "training adds none", else
"unresolved". Gates: G1 and G2 (stage 237's data and draws, its own checks and
outcomes), G3 (the exports), G4 (PC through the factory equals causal-learn's own on the 303, without the image and
with the image cut to one column). Described: f for every node, arrows, full-sample graphs, per-node words, each disease
node's partial R2 on the block given tier 0 (on all, trained and held-out subjects), cognition as a sink, FLAIR, the
blocks' acquisition R2.

Reused unchanged: score237 (merge_rows, variants, read_graph, summarize, PAIR, TAU), score232 (build_nodes, run_pc_t,
draw, composite, r2_beyond, SEED, SUBSAMPLE, COG), score226 (box_name), score225 (TIER1, TIER2), score225_a1
(clinical_table), seed_stability (reduce), score179 (acq_read). Copied verbatim: block_graph's linear_p and
residual_basis (stage 115).

    python score263.py OUT.json --codes DIR --work WORK --bank BANK --stage225-a1 A1.json --stage232 S232.json
        --stage237 S237.json --e512 PATTERN --u512 PATTERN [--merge a,b] [--jobs 16] [--quick]
    python score263.py rules OUT.json [--summary rules.txt]

Everything in OUT.json is an aggregate (shares, per-subsample yes/no, counts, node names, edges, R2); no per-subject
value leaves the job.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import chi2

SEEDS = (42, 1, 2)
ALPHA = 0.01
K = 20  # the block's components (stage 260 part S's cut)
IMAGE = "image"
TIER0 = ("age", "male", "apoe4")
DISEASE = ("ptau217", "ab42_40", "nfl", "gfap", "tau_pet", "cognition")  # the rules' D on ADNI
ADDS, NONE = 0.5, 0.5  # R263: stage 115b's B2 lines, "adds" lowered from 1.0 after the noise check (the user, 18 Dec)
ROBUST, FRAGILE = 0.70, 0.50  # stage 237's words (described here)
RESAMPLES = 100
VIEWS = ("T1", "FLAIR")  # an export's first code axis, as seed_stability.VIEWS
SPLITS = ("train", "val", "test")
ARMS = ("E512", "U512")
VARIANTS = ("T1", "sink", "FLAIR")  # T1 is ruled; the other two are described
UNITS = 512
STEPS = {"E512": 20000, "U512": 0}  # each arm's training step by its export's meta: a swapped pair would invert R263


def tier_of(name):
    if name in TIER0:
        return 0
    return 2 if name == "cognition" else 1


# --- the test and the graph ---------------------------------------------------------------------------------------


# Copied verbatim from stage 115's block_graph.py (the PC's audited copy, 8d225a1d9c10): importing it would pull in stage
# 115's data modules. test_score263 checks the copy against it and against the cluster's original on full-rank blocks.
RANK_TOL = 1e-8  # a residual direction counts when its singular value passes this share of its block's own norm


def residual_basis(a, zz):
    """An orthonormal basis of a's residuals on zz and its rank (code audit, 3 Dec). QR supplies a direction even for a
    constant or repeated column, which can pass for a perfect correlation; here such a column adds none."""
    r = a - zz @ np.linalg.lstsq(zz, a, rcond=None)[0]
    u, s, _ = np.linalg.svd(r, full_matrices=False)
    k = int(np.sum(s > RANK_TOL * np.linalg.norm(a)))
    return u[:, :k], k


def linear_p(x, y, z):
    """X independent of Y given Z: Bartlett's chi-square on the canonical correlations of X's and Y's residuals on Z
    (with an intercept), p*q degrees of freedom with p, q the residuals' ranks and r the conditioning set's. On
    full-rank blocks these are the column counts (the test as stage 115b ran it); a block with no residual variation
    is independent of the other (p-value 1)."""
    n = len(x)
    zz = np.ones((n, 1)) if z is None else np.column_stack([np.ones(n), z])
    (qx, p), (qy, q) = residual_basis(x, zz), residual_basis(y, zz)
    if p == 0 or q == 0:
        return 1.0
    rho = np.clip(np.linalg.svd(qx.T @ qy, compute_uv=False), 0, 1 - 1e-12)
    r = np.linalg.matrix_rank(zz) - 1
    stat = -(n - 1 - r - (p + q + 1) / 2) * float(np.sum(np.log1p(-rho ** 2)))
    return float(chi2.sf(max(stat, 0.0), p * q))




class BlockTest:
    """causal-learn's test interface over node column groups. Both sides one column: causal-learn's own Fisher z on
    the columns (the conditioning nodes' columns all counted); a side with more columns: stage 115b's partial
    canonical-correlation test. `sink`: a node index that never enters a conditioning set (a set holding it is answered
    "dependent", which is the same as not testing it)."""

    method = "block_fisherz"

    def __init__(self, x, groups, sink=None):
        from causallearn.utils.cit import FisherZ

        self.x, self.groups, self.sink = x, groups, sink
        self.linear_p = linear_p
        self.fisherz = FisherZ(x)
        self.cache, self.calls = {}, 0

    def __call__(self, i, j, S=None):
        cond = tuple(sorted(int(s) for s in (S if S is not None else ())))
        if self.sink is not None and self.sink in cond:
            return 0.0
        key = (min(int(i), int(j)), max(int(i), int(j)), cond)
        if key not in self.cache:
            gi, gj = self.groups[key[0]], self.groups[key[1]]
            cols = [c for s in cond for c in self.groups[s]]
            if len(gi) == 1 and len(gj) == 1:
                p = self.fisherz(gi[0], gj[0], cols)
            else:
                p = self.linear_p(self.x[:, gi], self.x[:, gj], self.x[:, cols] if cols else None)
            self.cache[key] = float(p)
            self.calls += 1
        return self.cache[key]


def run_block_pc(x, groups, names, sink=None, alpha=ALPHA):
    """causal-learn's pc with stage 237's tiers (score232.run_pc_t's background knowledge) and BlockTest plugged into
    its test factory (causal-learn's files unchanged): the adjacency set, the edges with marks (run_pc_t's format) and
    the graph object."""
    import causallearn.search.ConstraintBased.PC as P
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

    test = BlockTest(x, groups, None if sink is None else names.index(sink))
    nodes = [GraphNode(f"X{i + 1}") for i in range(len(names))]
    bk = BackgroundKnowledge()
    for node, name in zip(nodes, names):
        bk.add_node_to_tier(node, tier_of(name))
    bk.forbid_within_tier(0)
    dummy = x[:, [g[0] for g in groups]]  # pc_alg reads only the node count from the data it is given
    factory = P.CIT
    P.CIT = lambda data, method, **kwargs: test
    try:
        cg = P.pc(dummy, alpha, "fisherz", stable=True, background_knowledge=bk, show_progress=False)
    finally:
        P.CIT = factory
    g = cg.G.graph
    adj, edges = set(), []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if g[i, j] != 0 or g[j, i] != 0:
                adj.add(frozenset((names[i], names[j])))
                mark = "->" if (g[i, j] == -1 and g[j, i] == 1) else "<-" if (g[i, j] == 1 and g[j, i] == -1) else "--"
                edges.append([names[i], mark, names[j]])
    return adj, edges, cg


def standardize(x):
    sd = x.std(0)
    return (x - x.mean(0)) / np.where(sd > 0, sd, 1.0)


def image_graph(x, groups, names, sink, idx):
    """One graph on the given rows (all if idx is None), columns standardized on them: the image node's mark with each
    node it is adjacent to ("--"; "out": image -> node; "in": node -> image) and, full sample only, every edge."""
    xx = standardize(x if idx is None else x[idx])
    _, edges, _ = run_block_pc(xx, groups, names, sink)
    marks = {}
    for a, m, b in edges:
        if IMAGE in (a, b):
            other = b if a == IMAGE else a
            marks[other] = "--" if m == "--" else "out" if (m == "->") == (a == IMAGE) else "in"
    return marks, (edges if idx is None else None)


def summarize(full, subs, nodes):
    """Over the subsamples: f (adjacent), out (image -> node), in (node -> image) per node; the per-subsample yes/no;
    the full-sample neighbours and edges."""
    n = len(subs)
    return {"f": {d: sum(d in m for m, _ in subs) / n for d in nodes},
            "out": {d: sum(m.get(d) == "out" for m, _ in subs) / n for d in nodes},
            "in": {d: sum(m.get(d) == "in" for m, _ in subs) / n for d in nodes},
            "linked": {d: [d in m for m, _ in subs] for d in nodes},
            "full_neighbours": {d: full[0][d] for d in nodes if d in full[0]}, "full_edges": full[1]}


def words(freqs):
    if sum(f >= ROBUST for f in freqs) >= 2:
        return "robust"
    if sum(f < FRAGILE for f in freqs) >= 2:
        return "fragile"
    return "moderate"


def verdict(deltas):
    if all(d >= ADDS for d in deltas):
        return "training adds links"
    if sum(d < NONE for d in deltas) >= 2:
        return "training adds none"
    return "unresolved"


def deltas_of(arms, disease, variant="T1"):
    return [round(sum(arms["E512"][str(s)][variant]["f"][d] - arms["U512"][str(s)][variant]["f"][d] for d in disease), 6)
            for s in SEEDS]


# --- the exports and the blocks -----------------------------------------------------------------------------------


def load_code(path, bank):
    """An export's code (2, subjects, units) for every bank subject in the bank's order (training, validation, test).
    ValueError on another subject list or order, another shape, or a non-finite code (gate G3)."""
    parts = []
    with np.load(path) as e:
        for split in SPLITS:
            want = np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)
            if f"ids_{split}" not in e.files or not np.array_equal(e[f"ids_{split}"].astype(str), want):
                raise ValueError(f"{Path(path).name} does not hold the bank's {split} subjects in the bank's order")
            c = e[f"code_{split}"] if f"code_{split}" in e.files else None
            if c is None or c.ndim != 3 or c.shape[0] != 2 or c.shape[1] != len(want) or not np.isfinite(c).all():
                raise ValueError(f"{Path(path).name}: code_{split} is missing, misshapen or not finite")
            parts.append(c.astype(np.float64))
    return np.concatenate(parts, axis=1)


def export_step(path):
    """The training step an export's meta records (None when it records none)."""
    with np.load(path) as e:
        if "meta" not in e.files:
            return None
        meta = e["meta"].item()
    try:
        return json.loads(meta if isinstance(meta, str) else meta.decode()).get("step")
    except (ValueError, AttributeError):
        return None


def cut(code, n_train, k=K):
    """seed_stability.reduce: each view's top k principal components, units standardized and components fitted on the
    training subjects, for every subject: (2, subjects, k)."""
    import seed_stability as SS

    return SS.reduce(code, np.arange(n_train), k)


RANK_REL = 1e-4  # G3: float32 exports leave rounding directions near 1e-7 of the largest, which numpy's default counts


def block_rank(blk):
    """The centred, unstandardized block's rank (singular values above RANK_REL of the largest) and its smallest
    singular value's share of the largest."""
    sv = np.linalg.svd(blk - blk.mean(0), compute_uv=False)
    return int(np.sum(sv > RANK_REL * sv[0])), float(sv[-1] / sv[0])


def partial_r2(y, block, z):
    """y's share left by z (with an intercept) that the block explains, and its adjusted value."""
    import score232 as S

    r2 = S.r2_beyond(y, block, z)
    n, q0, k = len(y), z.shape[1], block.shape[1]
    adj = float(1 - (1 - r2) * (n - 1 - q0) / (n - 1 - q0 - k)) if n - 1 - q0 - k > 0 else None
    return {"r2": r2, "adjusted": adj, "n": int(n)}


# --- the job ------------------------------------------------------------------------------------------------------


def score(out, a):
    import score225 as S225
    import score225_a1 as A1
    import score232 as S
    import score237 as S7
    from joblib import Parallel, delayed

    t0 = time.time()
    ref40 = json.loads(Path(a.stage225_a1).read_text())
    ref232 = json.loads(Path(a.stage232).read_text())
    ref237 = json.loads(Path(a.stage237).read_text())
    resamples = 3 if a.quick else RESAMPLES
    pair = tuple(a.merge.split(","))
    report = {"stage": 263, "part": "adni", "alpha": ALPHA, "k": K, "quick": bool(a.quick), "resamples": resamples,
              "subsample": S.SUBSAMPLE, "pair": list(pair), "lines": {"adds": ADDS, "none": NONE},
              "words": {"robust": ROBUST, "fragile": FRAGILE}, "gate": {}}

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage 263 stops: {reason}")

    for name, ref in (("232", ref232), ("237", ref237)):
        if "stopped" in ref or ref.get("resamples") != resamples:
            stop(f"G2: stage {name}'s result is unusable here (stopped, or {ref.get('resamples')} subsamples, not "
                 f"{resamples})")
    if ref237.get("pair") != list(pair):
        stop(f"G2: stage 237 merged {ref237.get('pair')}, not {list(pair)}")

    # G1: stage 237's gate G1, unchanged
    try:
        nodes, boxes, rows, base, labels, labnames = S.build_nodes(a)
    except (ValueError, OSError, KeyError) as e:
        stop(str(e))
    ref_boxes = sorted(int(b) for b in ref40["selection"]["stability"])
    report["gate"]["boxes_equal"] = boxes == ref_boxes
    if boxes != ref_boxes:
        stop(f"G1: the 32 boxes differ from A1's ({boxes} against {ref_boxes})")
    clin, ok, _, _ = A1.clinical_table(labels, labnames, base, coverage=ref40["coverage"], min_cases=ref40["min_cases"])
    if list(clin) != ref40["clinical"]["kept"] or int(ok.sum()) != ref40["clinical"]["subjects"]:
        stop(f"G1: the clinical variables or subjects differ from A1's ({list(clin)} on {int(ok.sum())})")
    names = [S.S226.box_name(b) for b in boxes] + list(clin)
    data = {s: np.column_stack([nodes[s][b][rows] for b in boxes] + [clin[c] for c in clin])[ok] for s in SEEDS}
    del nodes
    same = {str(s): S.run_pc_t(data[s], names)[1] == ref40["graphs"][str(s)]["edges"] for s in SEEDS}
    report["gate"]["graphs_equal"] = same
    if not all(same.values()):
        stop(f"G1: the rebuilt graphs differ from A1's ({same})")
    if names != ref232["corr"]["names"]:
        stop("G1: the node names differ from stage 232's")
    dc = {str(s): float(np.abs(np.corrcoef(data[s].T) - np.array(ref232["corr"]["by_seed"][str(s)])).max())
          for s in SEEDS}
    report["gate"]["corr_max_difference"] = dc
    if max(dc.values()) > 1e-9:
        stop(f"G1: the correlation matrices differ from stage 232's ({dc})")
    if not set(pair) <= set(clin):
        stop(f"G1: the pair to merge {pair} is not among A1's clinical variables")
    bio = [c for c in clin if c in S225.TIER1]
    scores = [c for c in clin if c in S225.TIER2]
    bio_m = [S7.TAU if c == pair[0] else c for c in bio if c != pair[1]]
    disease = bio_m + [S.COG]
    if not a.subjects_from_bank and tuple(disease) != DISEASE:
        stop(f"G1: the disease nodes are {disease}, not the rules' {list(DISEASE)}")
    n = len(data[SEEDS[0]])
    comp, _, _ = S.composite(data[SEEDS[0]][:, [names.index(c) for c in scores]], names=scores)
    print(f"G1: A1's boxes, subjects ({n}), graphs and stage 232's correlation matrices rebuilt exactly "
          f"({time.time() - t0:.0f} s)", flush=True)

    # G2: stage 237's graphs b0 and b on the same draws give its stored outcomes exactly
    g2 = {}
    for s in SEEDS:
        var = S7.variants(data[s], names, comp, pair)
        todo = [(v, r) for v in ("b0", "b") for r in [None] + list(range(resamples))]
        res = Parallel(n_jobs=a.jobs, backend="loky")(
            delayed(S7.read_graph)(var[v][0], var[v][1], bio if v == "b0" else bio_m, var[v][2],
                                   None if r is None else S.draw(n, [S.SEED, int(s), 0, r])) for v, r in todo)
        for v in ("b0", "b"):
            got = [x for (vv, _), x in zip(todo, res) if vv == v]
            mine = json.loads(json.dumps(S7.summarize(got[0], got[1:], bio if v == "b0" else bio_m, var[v][2])))
            g2[f"{s}/{v}"] = mine == ref237["variants"][str(s)][v]
    report["gate"]["b0_b_equal_237"] = g2
    if not all(g2.values()):
        stop(f"G2: stage 237's graphs b0 and b on the same draws do not give its outcomes ({g2})")
    print(f"G2: stage 237's graphs b0 and b reproduced on its draws ({time.time() - t0:.0f} s)", flush=True)

    # the clinical side of graph b (the same in every seed: only the boxes change with the seed)
    md, mn = S7.merge_rows(data[SEEDS[0]], names, pair)
    clin_names = [c for c in mn if not S.S226.is_box(c) and S.tier_of(c) != 2]
    clin_m = md[:, [mn.index(c) for c in clin_names]]
    graph_names = [IMAGE] + clin_names + [S.COG]
    others = clin_names + [S.COG]
    del data

    # G3: the exports, cut to K components
    n_train = len(np.load(Path(a.bank) / "train_ids.npy", allow_pickle=True))
    blocks, g3 = {}, {}
    for arm, pattern in (("E512", a.e512), ("U512", a.u512)):
        for s in SEEDS:
            try:
                code = load_code(pattern.format(s), a.bank)
                step = export_step(pattern.format(s))
            except (ValueError, OSError, KeyError) as e:
                stop(f"G3: {arm} s{s}: {e}")
            if code.shape[2] != UNITS or step != STEPS[arm]:
                stop(f"G3: {arm} s{s}: {code.shape[2]} units at step {step}, not {UNITS} at step {STEPS[arm]}")
            c = cut(code, n_train)
            for v, view in enumerate(VIEWS):
                blk = c[v][rows][ok]
                rank, ratio = block_rank(blk) if np.isfinite(blk).all() else (0, 0.0)
                g3[f"{arm}/s{s}/{view}"] = {"units": int(code.shape[2]), "step": step,
                                            "finite": bool(np.isfinite(blk).all()), "rank": rank,
                                            "smallest_share": ratio}
                if not np.isfinite(blk).all() or rank != K:
                    stop(f"G3: {arm} s{s} {view}: the cut block is not finite or not of rank {K} (rank {rank})")
                blocks[(arm, s, view)] = blk
    report["gate"]["exports"] = g3
    trained = rows[ok] < n_train
    report.update({"subjects": n, "trained_on": int(trained.sum()), "held_out": int((~trained).sum()),
                   "disease": disease, "nodes": graph_names, "biomarkers": bio, "biomarkers_merged": bio_m})

    # G4: PC through the factory equals causal-learn's own on the 303 (no image; the image cut to one column)
    g4 = {}
    xc = np.column_stack([clin_m, comp])
    _, e_mine, _ = run_block_pc(standardize(xc), [[i] for i in range(xc.shape[1])], others)
    g4["no image"] = e_mine == S.run_pc_t(xc, others)[1]
    for s in SEEDS:
        x1 = np.column_stack([blocks[("E512", s, "T1")][:, :1], clin_m, comp])
        _, e1, _ = run_block_pc(standardize(x1), [[i] for i in range(x1.shape[1])], graph_names)
        g4[f"E512 s{s}, one column"] = e1 == S.run_pc_t(x1, graph_names)[1]
    report["gate"]["factory_equals_pc"] = g4
    if not all(g4.values()):
        stop(f"G4: PC through the factory differs from causal-learn's own ({g4})")
    save()
    print(f"G3, G4 pass; {report['trained_on']} of the {n} trained on by E512 ({time.time() - t0:.0f} s)", flush=True)

    # the graphs: per arm, seed and variant, the full sample and the subsamples (stage 232's draws)
    groups = [list(range(K))] + [[K + i] for i in range(len(others))]
    arms = {arm: {str(s): {} for s in SEEDS} for arm in ARMS}
    for s in SEEDS:
        draws = [None] + [S.draw(n, [S.SEED, int(s), 0, r]) for r in range(resamples)]
        todo = [(arm, v, i) for arm in ARMS for v in VARIANTS for i in range(len(draws))]
        res = Parallel(n_jobs=a.jobs, backend="loky")(
            delayed(image_graph)(np.column_stack([blocks[(arm, s, "FLAIR" if v == "FLAIR" else "T1")], clin_m, comp]),
                                 groups, graph_names, S.COG if v == "sink" else None, draws[i])
            for arm, v, i in todo)
        for arm in ARMS:
            for v in VARIANTS:
                got = [x for (aa, vv, _), x in zip(todo, res) if aa == arm and vv == v]
                arms[arm][str(s)][v] = summarize(got[0], got[1:], others)
        print(f"s{s}: {len(todo)} graphs ({time.time() - t0:.0f} s)", flush=True)
    report["arms"] = arms

    # R263 and the per-node words
    dl = deltas_of(arms, disease)
    report["r263"] = {"deltas": dl, "verdict": verdict(dl)}
    report["node_words"] = {arm: {d: {"f": [arms[arm][str(s)]["T1"]["f"][d] for s in SEEDS],
                                      "word": words([arms[arm][str(s)]["T1"]["f"][d] for s in SEEDS])}
                                  for d in others} for arm in ARMS}
    report["described_deltas"] = {v: deltas_of(arms, disease, v) for v in VARIANTS if v != "T1"}
    save()

    # described: how much of each disease node the block reads given tier 0 (all, trained, held-out subjects)
    import score179 as SX

    t0c = np.column_stack([clin_m[:, clin_names.index(c)] for c in TIER0])
    target = {d: (comp if d == S.COG else clin_m[:, clin_names.index(d)]) for d in disease}
    r2 = {}
    for (arm, s, view), blk in blocks.items():
        r2[f"{arm}/s{s}/{view}"] = {
            d: {"all": partial_r2(y, blk, t0c), "trained": partial_r2(y[trained], blk[trained], t0c[trained]),
                "held_out": partial_r2(y[~trained], blk[~trained], t0c[~trained])} for d, y in target.items()}
    report["partial_r2"] = r2
    with np.load(Path(a.work) / "inputs.npz") as w:
        acq = np.asarray(w["acq"], np.float64)[ok] if "acq" in w.files else None
    keys = [k for k in blocks if k[2] == "T1"]
    vals = (Parallel(n_jobs=min(a.jobs, len(keys)), backend="loky")(delayed(SX.acq_read)(blocks[k], acq) for k in keys)
            if acq is not None else [None] * len(keys))
    report["acquisition_r2"] = {f"{arm}/s{s}/{view}": (None if v is None else float(v))
                                for (arm, s, view), v in zip(keys, vals)}
    report["seconds"] = round(time.time() - t0)
    save()
    print(f"R263: {report['r263']['verdict']} (deltas {dl}; {report['seconds']} s)", flush=True)


# --- the rules ----------------------------------------------------------------------------------------------------


def fmt(x):
    return "-" if x is None else f"{x:.3f}"


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 263: stopped: {rep['stopped']}\n"
    else:
        g, d = rep["gate"], rep["disease"]
        lines = [f"== Stage 263, ADNI: the image as one block node ({rep['k']} components of each arm's code) in stage "
                 f"237's graph b; {rep['subjects']} subjects ({rep['trained_on']} trained on by E512); "
                 f"{rep['resamples']} subsamples of {rep['subsample']:.0%} per seed (stage 232's draws); alpha "
                 f"{rep['alpha']}",
                 f"-- gates: G1 {g['boxes_equal'] and all(g['graphs_equal'].values())} (correlation matrices within "
                 f"{max(g['corr_max_difference'].values()):.1e} of stage 232's); G2 {all(g['b0_b_equal_237'].values())}; "
                 f"G3 {all(x['rank'] == rep['k'] and x['finite'] for x in g['exports'].values())}; G4 "
                 f"{all(g['factory_equals_pc'].values())}",
                 f"-- nodes: {', '.join(rep['nodes'])}; disease nodes: {', '.join(d)}"]
        for s in map(str, SEEDS):
            for arm in ARMS:
                t = rep["arms"][arm][s]["T1"]
                lines.append(f"-- s{s} {arm} (T1): f " + ", ".join(f"{x} {t['f'][x]:.2f}" for x in t["f"])
                             + "; full sample: image - " + (", ".join(f"{x} ({m})" for x, m in t["full_neighbours"].items())
                                                           or "none"))
        for v, dv in rep["described_deltas"].items():
            lines.append(f"-- described, {v}: deltas " + " / ".join(f"{x:+.2f}" for x in dv) + "; E512 f "
                         + "; ".join(f"s{s} " + ", ".join(f"{x} {rep['arms']['E512'][str(s)][v]['f'][x]:.2f}" for x in d)
                                     for s in SEEDS))
        for arm in ARMS:
            lines.append(f"-- {arm} per node (T1): " + "; ".join(
                f"{x} {w['word']} (" + "/".join(f"{f:.2f}" for f in w["f"]) + ")" for x, w in rep["node_words"][arm].items()))
        for key in [k for k in rep["partial_r2"] if k.endswith("/T1")]:
            lines.append(f"-- partial R2 given tier 0, {key}: " + ", ".join(
                f"{x} {v['all']['r2']:.3f} (adj {fmt(v['all']['adjusted'])}; trained {fmt(v['trained']['adjusted'])}, "
                f"held out {fmt(v['held_out']['adjusted'])})" for x, v in rep["partial_r2"][key].items()))
        lines.append("-- acquisition R2 (T1 blocks): " + ", ".join(f"{k} {fmt(v)}" for k, v in rep["acquisition_r2"].items()))
        r = rep["r263"]
        lines.append(f"rule R263: deltas " + " / ".join(f"{x:+.2f}" for x in r["deltas"]) + f" (lines: adds >= "
                     f"{rep['lines']['adds']} in all seeds, none < {rep['lines']['none']} in two) -> {r['verdict']}")
        text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("out")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        rules(a.out, a.summary)
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    for k in ("codes", "work", "bank", "stage225-a1", "stage232", "stage237", "e512", "u512"):
        p.add_argument(f"--{k}", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--merge", default="tau_meta_temporal,tau_entorhinal")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    p.add_argument("--quick", action="store_true", help="PC stand-in test only: 3 subsamples per seed")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
