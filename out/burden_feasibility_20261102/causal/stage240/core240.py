"""Stage 240's statistic, shared by the null simulation (noise240.py, PC) and the scorer (score240.py, cluster) so the
two cannot drift. Rules in causal/stage240/NOTES.md, written 16 Dec 2026 before this code and before any result.

For each seed of a 20-unit code: W, its whole code; S, the part the other two seeds' codes predict (stage 188's split,
memorisation.decompose); O = W - S. J is the seeds' codes side by side; J20 is J's top 20 principal components, fitted
on the training subjects. Each is read by stage 187's cross-fitted K' readout (retrain.read's code, plus the training
subjects' R2 from the same predictions). M is width.per_measure's seeds' median of the view-averaged R2, averaged over
the measures the image reads at .10 or more. Delta_K = M(S) - M(W) and Delta_J = M(J) - M(W) are paired over 1,000
resamples of subjects and read on the held-out subjects. Torch-free.

Run with PYTHONPATH=<stage240>:<stage187>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import numpy as np

import adni_anchors as A
import code_to_code as T
import memorisation as MEM
import own_parts as O
import recross as RC
import width as W

VIEWS = ("T1", "FLAIR")
TABLES = (("whole", 0), ("own", W.RULE_K))
SETS = ("heldout", "all", "train")
RULE_SET = "heldout"
SEED = 181  # stage 181's resamples, as stages 187 and 205
FLOOR = 0.01  # each margin is at least stage 187's level margin
BOUND = 0.03  # the interval bounds in rules K and J (stage 187's .03)
S_J = 0.02  # gate S_J: stage 181's check S_w
TOP = 20  # J20
QUANTILE = 95
MOVERS = 10

READINGS = {  # NOTES.md, with correction 1 (16 Dec 17:45): "keeps, adds" is the simulation's N1 pattern
    ("keeps", "adds nothing"): "the anatomy sits in what the seeds reproduce",
    ("keeps", "adds"): "each seed holds anatomy the others lack",
    ("loses", "adds"): "each seed holds anatomy the others lack, and the split loses part of what the median seed reads",
    ("loses", "adds nothing"): "the own part carries anatomy the other seeds also hold but the split does not predict "
                               "(a limit of the split; described)",
}


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


# --- the representations ---------------------------------------------------------------------------------------------


def split(codes, labels):
    """codes: seed -> (training (2, n, d), new (2, m, d)). Returns seed -> {"whole", "shared", "own"} -> (training,
    new), each standardized on the training subjects (stage 188's memorisation.decompose, unchanged), and seed -> the
    split's information (grid point and cross-seed share per view)."""
    parts, info = {}, {}
    for s in codes:
        parts[s], info[s] = MEM.decompose(codes, s, labels)
    return parts, info


def joined(parts):
    """The seeds' whole codes side by side, per view: (training (2, n, 3d), new (2, m, 3d))."""
    train = np.concatenate([parts[s]["whole"][0] for s in parts], axis=2)
    new = np.concatenate([parts[s]["whole"][1] for s in parts], axis=2)
    return train, new


def top_components(train, new, k=TOP):
    """Per view, the top k principal components of the training rows, with the new rows projected on them."""
    tr, ne = [], []
    for v in range(train.shape[0]):
        mu = train[v].mean(0)
        _, _, vt = np.linalg.svd(train[v] - mu, full_matrices=False)
        tr.append((train[v] - mu) @ vt[:k].T)
        ne.append((new[v] - mu) @ vt[:k].T)
    return np.stack(tr), np.stack(ne)


def derived(parts, prefix="", own=True):
    """This stage's representations in adni_anchors.representations' form, label -> (kind, units, parent, training
    (2, n, d), new (2, m, d)): <prefix>S_s<seed>, <prefix>O_s<seed> (if own), <prefix>J and <prefix>J20."""
    reps = {}
    for s, p in parts.items():
        reps[f"{prefix}S_s{s}"] = ("shared", p["shared"][0].shape[2], None, *p["shared"])
        if own:
            reps[f"{prefix}O_s{s}"] = ("own", p["own"][0].shape[2], None, *p["own"])
    j_tr, j_new = joined(parts)
    reps[f"{prefix}J"] = ("joined", j_tr.shape[2], None, j_tr, j_new)
    reps[f"{prefix}J20"] = ("joined_top", TOP, f"{prefix}J", *top_components(j_tr, j_new))
    return reps


def noise_rep(n_train, n_new, units=20, seed=240):
    """A representation of pure noise (described: what a 20-column code reads by chance through the same scorer)."""
    rng = np.random.default_rng(seed)
    return ("noise", units, None, rng.standard_normal((2, n_train, units)), rng.standard_normal((2, n_new, units)))


# --- the readout -----------------------------------------------------------------------------------------------------


def counts_of(idx, n):
    """(resamples, n) multiplicities of adni_anchors.boot_indices' resamples."""
    return np.stack([np.bincount(row, minlength=n) for row in idx]).astype(np.float64)


def boot_r2(y, p, counts):
    """adni_anchors.boot_r2 from multiplicities: the same R2 per resample and target (a test checks it to 1e-9),
    without (chunk, n, targets) temporaries."""
    if y.shape != p.shape:
        raise ValueError(f"targets {y.shape} and predictions {p.shape} differ in shape")
    mu = y.mean(0)
    yc, pc = y - mu, p - mu
    m = counts.sum(1, keepdims=True)
    s1 = counts @ yc
    return 1.0 - (counts @ (yc - pc) ** 2) / (counts @ yc**2 - s1**2 / m)


def read(reps, rows_tr, rows_he, y, folds, counts, sets=SETS):
    """retrain.read (stage 187) for all subjects and for the held-out subjects, plus the training subjects alone, all
    from the same cross-fitted K' predictions: set -> label -> view -> {"kernel": R2 per measure}, and set -> (label,
    view) -> (resamples, measures). counts: set -> multiplicities of stage 181's resamples (counts_of). "all" is always
    computed (the readable set uses it)."""
    n_tr = len(rows_tr)
    sets = tuple(dict.fromkeys(("all", *sets)))
    r2 = {key: {} for key in sets}
    boot = {key: {} for key in sets}
    for label, rep in reps.items():
        for v, view in enumerate(VIEWS):
            x = np.concatenate([np.asarray(rep[3][v], dtype=np.float64)[rows_tr],
                                np.asarray(rep[4][v], dtype=np.float64)[rows_he]])
            _, pred = RC.cross_predict(x, y, folds, standardize_y=False)
            p = pred["kernel"]
            r2["all"].setdefault(label, {})[view] = {"kernel": A.r2(y, p)}
            boot["all"][(label, view)] = boot_r2(y, p, counts["all"])
            if "heldout" in sets:
                r2["heldout"].setdefault(label, {})[view] = {"kernel": A.r2(y[n_tr:], p[n_tr:])}
                boot["heldout"][(label, view)] = boot_r2(y[n_tr:], p[n_tr:], counts["heldout"])
            if "train" in sets:
                r2["train"].setdefault(label, {})[view] = {"kernel": A.r2(y[:n_tr], p[:n_tr])}
                boot["train"][(label, view)] = boot_r2(y[:n_tr], p[:n_tr], counts["train"])
    return r2, boot


def statistics(r2, boot, readable, groups, contrasts):
    """groups: name -> representation labels (a group's seeds, or one label). M per group and set of subjects, and
    each contrast (name -> (minuend, subtrahend)), paired per measure; both over the readable measures."""
    out = {"readable": int(readable.sum()), "M": {}, "delta": {}}
    per = {}
    sets = [key for key in SETS if key in r2]
    for g, labs in groups.items():
        per[g] = {}
        for key in sets:
            p, s = W.per_measure(r2[key], boot[key], labs)
            per[g][key] = (p, s)
            out["M"].setdefault(g, {})[key] = summary(p[readable].mean(), s[:, readable].mean(1))
    for name, (a, b) in contrasts.items():
        for key in sets:
            d, ds = per[a][key][0] - per[b][key][0], per[a][key][1] - per[b][key][1]
            out["delta"].setdefault(name, {})[key] = summary(d[readable].mean(), ds[:, readable].mean(1))
    return out, per


def movers(per, contrasts, readable, names, n=MOVERS, key=RULE_SET):
    """Per contrast, the n readable measures whose per-measure difference is largest in size (names and values)."""
    out = {}
    cols = np.where(readable)[0]
    for name, (a, b) in contrasts.items():
        d = per[a][key][0] - per[b][key][0]
        order = cols[np.argsort(-np.abs(d[cols]))][:n]
        out[name] = [[str(names[j]), round(float(d[j]), 4)] for j in order]
    return out


def anatomy(reps, rows_tr, rows_he, x_tr, x_he, groups, contrasts, names=None, log=print, sets=SETS):
    """Both tables (FreeSurfer's whole table and the own parts at k = 5, own_parts.own on the training rows) through
    the readout. reps must hold "image" (the readable set: the image reads a measure at .10 or more over all
    subjects, either view)."""
    n_tr, n = len(rows_tr), len(rows_tr) + len(rows_he)
    folds = T.fold_list(n)
    counts = {"all": counts_of(A.boot_indices(n, seed=SEED), n),
              "heldout": counts_of(A.boot_indices(n - n_tr, seed=SEED), n - n_tr),
              "train": counts_of(A.boot_indices(n_tr, seed=SEED), n_tr)}
    out = {"subjects": {"train": n_tr, "heldout": n - n_tr}, "measures": int(x_tr.shape[1])}
    tables = [np.vstack(O.own(x_tr, x_he, k)[:2]) for _, k in TABLES]
    # K' chooses its ridge penalty and kernel setting per column, so both tables share one cross-fit per
    # representation and view (the same predictions as one call per table; a test checks it)
    r2_all, boot_all = read(reps, rows_tr, rows_he, np.hstack(tables), folds, counts, sets)
    edges = np.cumsum([0] + [y.shape[1] for y in tables])
    for (key, k), lo, hi in zip(TABLES, edges[:-1], edges[1:]):
        r2 = {s: {lab: {v: {"kernel": r["kernel"][lo:hi]} for v, r in per.items()} for lab, per in d.items()}
              for s, d in r2_all.items()}
        boot = {s: {lv: b[:, lo:hi] for lv, b in d.items()} for s, d in boot_all.items()}
        img = r2["all"]["image"]
        readable = np.maximum(img["T1"]["kernel"], img["FLAIR"]["kernel"]) >= W.READABLE
        stats, per = statistics(r2, boot, readable, groups, contrasts)
        if names is not None:
            stats["movers"] = movers(per, contrasts, readable, names)
        out[key] = stats
        log(f"anatomy {key}: {stats['readable']} readable; held-out M "
            + ", ".join(f"{g} {m[RULE_SET]['point']:.4f}" for g, m in stats["M"].items()))
    return out


# --- the rules -------------------------------------------------------------------------------------------------------


def verdict_k(d, m):
    """Rule K on one table's Delta_K = M(S) - M(W)."""
    if d["point"] <= -m and d["hi"] < 0:
        return "loses"
    if d["point"] > -m and d["lo"] > -BOUND:
        return "keeps"
    return "unresolved"


def verdict_j(d, m):
    """Rule J on one table's Delta_J = M(J) - M(W) (or J20's, where gate S_J fails). "Dilutes" is checked before "adds
    nothing", which it would also satisfy."""
    if d["point"] >= m and d["lo"] > 0:
        return "adds"
    if d["point"] <= -BOUND and d["hi"] < 0:
        return "dilutes"
    if d["point"] < m and d["hi"] < BOUND:
        return "adds nothing"
    return "unresolved"


def gate_sj(m_group, key=RULE_SET):
    """Gate S_J on one table: M(J) >= M(J20) - .02 on the rule's subjects."""
    return m_group["J"][key]["point"] >= m_group["J20"][key]["point"] - S_J


def reading(k, j):
    return READINGS.get((k, j), "described as it comes")


def margin(values):
    """The 95th percentile of a null statistic over draws, at least FLOOR."""
    return max(FLOOR, float(np.percentile(values, QUANTILE)))
