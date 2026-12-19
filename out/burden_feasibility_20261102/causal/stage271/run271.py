"""Stage 271's run (rules: causal/stage271/NOTES.md, written 19 Dec 16:05 before any result). Labels only score.

Arms (inputs): O the oracle (the gate), C{seed} stage 171's codes, P the parcels' scan components, Cn{seed} C fitted on
1,121 subjects, Cm{seed} C remixed by a flow. Methods: H heads (InfoNCE + alignment), L linear CCA at |S|, I InfoNCE
alone (described), F the untrained heads (described). One JSON per (arm, method, head seed) in OUT_DIR, holding each
pair's truth, the four codes' reads, m_k and the verdict; side A's T1 codes of H and I are kept for agreement reads.

    python run271.py ARM [ARM ...] --methods H L I F [--seeds 0 1 2] [--out run] [--jobs 12] [--device cuda]
    ARM: O | C166 ... C170 | P | Cn166 ... | Cm166 ...
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core271 as K  # noqa: E402

INPUTS = HERE / "inputs"
KNOWN = HERE / "known"
ORACLE_GAMMA, ORACLE_NOISE, ORACLE_SEED = 2.0, 0.1, 271
REMIX_GAMMA, REMIX_SEED = 3.0, 271
ADNI_N, ADNI_SEED = 1121, 271
HEAD_SEEDS = (0, 1, 2)


# --- inputs and truth ------------------------------------------------------------------------------------------------


def standardize_split(tr, te):
    mu, sd = tr.mean(1, keepdims=True), tr.std(1, keepdims=True)
    return (tr - mu) / sd, (te - mu) / sd


def oracle():
    import noise271 as N

    z_tr, z_te = K.factors("train"), K.factors("test")
    sets = K.step_a_sets()
    inputs = N.oracle_inputs(z_tr, z_te, sets, np.random.default_rng(ORACLE_SEED), gamma=ORACLE_GAMMA,
                             noise=ORACLE_NOISE)
    return {c: v[0] for c, v in inputs.items()}, {c: v[1] for c, v in inputs.items()}, K.status_from_sets(sets)


def codes(seed):
    d = np.load(INPUTS / f"codes_s{seed}.npz", allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    if not np.allclose(d["train_zc"][:, K.COLUMNS], K.factors("train"), atol=1e-4) or \
            not np.allclose(d["test_zc"][:, K.COLUMNS], K.factors("test"), atol=1e-4):
        raise SystemExit("the exported rows are not the bank's subjects in order")
    tr, te = {}, {}
    for c in K.PARCELS:
        lo, hi = meta["blocks"][c]
        a = np.stack([d["train_t1"][:, lo:hi], d["train_flair"][:, lo:hi]]).astype(np.float64)
        b = np.stack([d["test_t1"][:, lo:hi], d["test_flair"][:, lo:hi]]).astype(np.float64)
        tr[c], te[c] = standardize_split(a, b)
    reads = json.loads((KNOWN / "code_reads.json").read_text())["reads"][str(seed)]
    return tr, te, {c: K.status_from_reads(reads[c]) for c in K.PARCELS}


def components():
    d = np.load(INPUTS / "components.npz", allow_pickle=True)
    tr, te = {}, {}
    for c in K.PARCELS:
        a = np.stack([d[f"train_{v}_{c}"] for v in K.VIEWS]).astype(np.float64)
        b = np.stack([d[f"test_{v}_{c}"] for v in K.VIEWS]).astype(np.float64)
        tr[c], te[c] = standardize_split(a, b)
    step_a = json.loads(K.STEP_A.read_text())
    st = {c: K.status_from_reads({v: [step_a["regions"][c][v]["unique"][f] for f in K.NAMES] for v in K.VIEWS})
          for c in K.PARCELS}
    return tr, te, st


def remixed(tr, te):
    out_tr, out_te = {}, {}
    for k, c in enumerate(K.PARCELS):
        fwd, _ = K.make_flow(np.random.default_rng(REMIX_SEED + k), tr[c].shape[-1], REMIX_GAMMA)
        a = np.stack([fwd(x) for x in tr[c]])
        b = np.stack([fwd(x) for x in te[c]])
        out_tr[c], out_te[c] = standardize_split(a, b)
    return out_tr, out_te


def adni_rows():
    return np.sort(np.random.default_rng(ADNI_SEED).permutation(2000)[:ADNI_N])


def load_arm(arm):
    """(fitting inputs, reading inputs, statuses, fitting rows or None)."""
    if arm == "O":
        return (*oracle(), None)
    if arm == "P":
        return (*components(), None)
    kind, seed = arm.rstrip("0123456789"), int(arm.lstrip("CnmP"))
    tr, te, st = codes(seed)
    if kind == "C":
        return tr, te, st, None
    if kind == "Cn":
        return tr, te, st, adni_rows()
    if kind == "Cm":
        tr, te = remixed(tr, te)
        return tr, te, st, None
    raise SystemExit(f"unknown arm {arm}")


# --- reads -----------------------------------------------------------------------------------------------------------


def _init_worker():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"


def read_codes(codes_list, targets):
    """Reads each code (n, d) of codes_list against every target column: list of (T,) arrays."""
    return [K.kernel_r2_multi(c, targets) for c in codes_list]


def pair_targets(res, shared, unique):
    return np.column_stack([res.w(k, shared) for k in shared] + [res.r(k, shared) for k in unique])


def submit_input_reads(pool, te, truths, pair_list, res):
    """Futures: per pair, the inputs' reads of w_k (parcels i and j, both views)."""
    futs = {}
    for p, (i, j) in enumerate(pair_list):
        shared, _ = truths[p]
        if not shared:
            continue
        tg = np.column_stack([res.w(k, shared) for k in shared])
        futs[p] = pool.submit(read_codes, [te[i][0], te[i][1], te[j][0], te[j][1]], tg)
    return futs


def submit_code_reads(pool, emb, truths, res):
    futs = {}
    for p, row in enumerate(emb):
        if row is None:
            continue
        shared, unique = truths[p]
        futs[p] = pool.submit(read_codes, [row[0][0], row[0][1], row[1][0], row[1][1]],
                              pair_targets(res, shared, unique))
    return futs


# --- methods ---------------------------------------------------------------------------------------------------------


def run_method(method, seed, tr, te, pair_list, truths, rows, device):
    """Embeddings [P][side][view] -> (n_te, d) (None for unreadable pairs) and per-pair losses (or None)."""
    import heads271 as H

    readable = [p for p in range(len(pair_list)) if truths[p][0]]
    sub = [pair_list[p] for p in readable]
    losses = None
    if method == "L":
        widths = [len(truths[p][0]) for p in readable]
        e = K.cca_embed(tr, te, sub, widths, rows)
    else:
        widths = [len(truths[p][0]) + 1 for p in readable]
        if method == "F":
            model = H.untrained(tr, sub, widths, seed, device)
        else:
            model, losses = H.train(tr, sub, widths, seed, device, rows=rows, align=H.ALIGN if method == "H" else 0.0)
        e = H.embed(model, te, sub, device)
    emb = [None] * len(pair_list)
    loss_out = [None] * len(pair_list)
    for k, p in enumerate(readable):
        emb[p] = e[k]
        if losses is not None:
            loss_out[p] = float(losses[k])
    return emb, loss_out


def verdicts(truths, code_reads, input_reads):
    rows = []
    for p, (shared, unique) in enumerate(truths):
        if not shared:
            rows.append(None)
            continue
        reads = [{**{k: float(r[n]) for n, k in enumerate(shared)},
                  **{k: float(r[len(shared) + n]) for n, k in enumerate(unique)}} for r in code_reads[p]]
        m = {k: float(min(x[n] for x in input_reads[p])) for n, k in enumerate(shared)}
        ok, missing, leaking = K.pair_verdict(shared, unique, reads, m)
        rows.append({"reads": reads, "m": m, "recovered": bool(ok), "missing": missing, "leaking": leaking})
    return rows


def run(arms, methods, seeds, out, jobs, device):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pair_list = K.pairs()
    z_tr, z_te = K.factors("train"), K.factors("test")
    res = K.Residualizer(z_tr, z_te)
    cache = out / "residuals.npz"
    if cache.exists():
        c = np.load(cache)
        res.cache = {tuple(int(x) for x in k.split("_") if x != ""): c[k] for k in c.files}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(jobs, mp_context=ctx, initializer=_init_worker) as pool:
        for arm in arms:
            t0 = time.time()
            tr, te, st, rows = load_arm(arm)
            truths = [K.pair_truth(st[i], st[j]) for i, j in pair_list]
            before = set(res.cache)
            res.fill([g for s, u in truths for g in res.needed(s, u)], jobs)
            if set(res.cache) != before:
                np.savez(cache, **{"_".join(map(str, k)) or "_": v for k, v in res.cache.items()})
            inp_futs = submit_input_reads(pool, te, truths, pair_list, res)
            pending = []
            for method in methods:
                for seed in (seeds if method in ("H",) else seeds[:1]):
                    path = out / f"{arm}_{method}_s{seed}.json"
                    if path.exists():
                        continue
                    t1 = time.time()
                    emb, losses = run_method(method, seed, tr, te, pair_list, truths, rows, device)
                    futs = submit_code_reads(pool, emb, truths, res)
                    keep = {p: emb[p][0][0].astype(np.float32) for p in range(len(pair_list)) if emb[p] is not None}
                    if method in ("H", "I"):
                        np.savez_compressed(out / f"{arm}_{method}_s{seed}_sideA_T1.npz",
                                            **{f"p{p}": v for p, v in keep.items()})
                    pending.append((path, arm, method, seed, futs, losses, time.time() - t1))
                    print(f"{arm} {method} s{seed}: fitted in {time.time() - t1:.0f}s; reads queued", flush=True)
            input_reads = {p: [r for r in f.result()] for p, f in inp_futs.items()}
            for path, arm_, method, seed, futs, losses, fit_s in pending:
                code_reads = {p: f.result() for p, f in futs.items()}
                rows_v = verdicts(truths, [code_reads.get(p) for p in range(len(pair_list))], input_reads)
                for p, r in enumerate(rows_v):
                    if r is not None:
                        r["loss"] = losses[p]
                readable = [r for r in rows_v if r is not None]
                record = {"arm": arm_, "method": method, "seed": seed, "pairs": pair_list,
                          "truths": [[list(s), list(u)] for s, u in truths], "rows": rows_v, "fit_seconds": fit_s,
                          "recovered": sum(r["recovered"] for r in readable), "readable": len(readable),
                          "fitting_rows": None if rows is None else len(rows)}
                path.write_text(json.dumps(record, indent=1))
                print(f"{arm_} {method} s{seed}: recovered {record['recovered']} of {record['readable']}", flush=True)
            print(f"{arm} done in {time.time() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+")
    p.add_argument("--methods", nargs="+", default=["H", "L"])
    p.add_argument("--seeds", type=int, nargs="+", default=list(HEAD_SEEDS))
    p.add_argument("--out", default=str(HERE / "run"))
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    run(a.arms, a.methods, a.seeds, a.out, a.jobs, a.device)


if __name__ == "__main__":
    main()
