"""Stage 326, before the rules (no training; codes that already exist): two questions about the treatment-effect test.

A. Price: how much bias does leaving a factor out of the true factors add, for sulcal width and for the linked spot?
B. Width: a joined regional code has many more units than the whole-brain code it is added to. Can the estimator still use
   it? Known answers: whole-brain codes that lack the feature (stage 295's 10-unit codes on bank a40; stage 302's W codes),
   joined with regional codes that hold it (stage 300's 16 regions on the main bank, where sulcal is at full strength;
   stage 302's cube code Rr with stage 300's other 15 regions). Same 1,000 people throughout.

Stage 298's task and estimator, for any number of factors and any lost factor (task() equals score298.paired_task on its
eight; test326.py). "equal": the regional code is scaled so that it and the whole-brain code have the same total variance.

    python power326.py sulcal|spot [WORKERS] [TASKS]        from the repository root
"""

import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(D.parents[1]), str(HERE.parent / "stage302"), str(HERE.parent / "stage298")]
from sklearn.model_selection import KFold  # noqa: E402

import effect302 as E  # noqa: E402
import score298 as S8  # noqa: E402


def task(z, seed, folds, j):
    """score298.paired_task for any factors: factor j confounds treatment and outcome (on) or is in neither (off)."""
    from eval.causal.tabular_scm import simulate_tabular

    ref = simulate_tabular(z, seed=seed)
    w = ref.covariates
    streams = np.random.SeedSequence(seed).spawn(5)
    signs = np.random.default_rng(streams[0]).choice((-1.0, 1.0), size=z.shape[1])
    rng = np.random.default_rng(streams[2])
    uniform, noise = rng.random(len(z)), rng.standard_normal(len(z))
    terms = (z - z.mean(axis=0)) / z.std(axis=0) * signs
    q = terms.sum(axis=1)
    on = (q - q.mean()) / q.std()
    out = {}
    for key, image in (("on", on), ("off", on - terms[:, j] / q.std())):
        index = image + (w[:, 0] + w[:, 1]) / np.sqrt(3.2)
        p = 0.1 + 0.8 / (1 + np.exp(-np.clip(index, -700, 700)))
        a = (uniform < p).astype(int)
        if key == "on":
            np.testing.assert_array_equal(a, ref.treatment)
        out[key] = w, a, index + 0.5 * w[:, 2] + noise + a
    return out


def joined(whole, blocks, equal=False):
    """The whole-brain code with the regional blocks beside it, each code divided by its RMS column SD (effect302.block)."""
    region = np.hstack([E.block(b) for b in blocks])
    if equal:
        region = region * np.sqrt(whole.shape[1] / region.shape[1])
    return np.c_[E.block(whole), region]


def load(which):
    """(factors, lost factor's column, {(seed, view): {set: (columns, tabular)}})."""
    rows = json.loads((D / "causal/stage295/run/scores.json").read_text())["rows"]
    sets, z = {}, None
    for i, seed in enumerate(range(6, 11)):
        with np.load(D / f"causal/stage300/codes/er_s{166 + i}.npz") as b:
            regional, zc = b["code_test"].astype(float), b["zc_test"]
        if which == "sulcal":
            path = D.parents[1] / rows[f"a40_c10_s{seed}"]["path"]
        else:
            path = D / f"causal/stage302/bundles/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_codebatch_predict0_c11_20k_s{seed}.npz"
            with np.load(str(path).replace("s302a_codebatch_predict0_c11", "s302a_cube_nb1999_codebatch_predict0_c8")) as b:
                cube = [b["emb_view1"].astype(float), b["emb_view2"].astype(float)]
        with np.load(path, allow_pickle=True) as b:
            names = json.loads(str(b["meta"]))["content_factor_names"]
            z, codes = b["z_content"].astype(float), [b["emb_view1"].astype(float), b["emb_view2"].astype(float)]
        assert np.array_equal(z[:, 0].astype(np.float32), zc[:, 0].astype(np.float32)), "other people"
        j = names.index(which)
        for v, view in enumerate(("T1", "FLAIR")):
            w, r = codes[v], [regional[v][:, 8 * k : 8 * k + 8] for k in range(16)]
            if which == "spot":
                r[9] = cube[v]  # the region that holds the spot, in g09's place
            few = [r[9]] if which == "spot" else [r[k] for k in (0, 4, 8, 12)]
            order = np.random.default_rng(302 + seed).permutation(len(w))
            cell = {"alone": (E.block(w), 0), "few": (joined(w, few), 0), "all": (joined(w, r), 0), "all equal": (joined(w, r, True), 0),
                    "shuffled": (joined(w, [x[order] for x in r]), 0), "shuffled equal": (joined(w, [x[order] for x in r], True), 0),
                    "given": (np.c_[z[:, j], E.block(w)], 1)}
            sets[seed, view] = cell
    return z, j, sets


def one(seed):
    out = []
    for key, (w, a, y) in task(Z, seed, FOLDS, J).items():
        for arm, x in (("without", np.c_[w, np.delete(Z, J, axis=1)]), ("with", np.c_[w, Z])):
            out.append((key, arm, None, S8.fit(a, y, x, FOLDS, x.shape[1])[0]))
        for cell, kinds in SETS.items():
            for kind, (x, tabular) in kinds.items():
                out.append((key, kind, cell, S8.fit(a, y, np.c_[w, x], FOLDS, w.shape[1] + tabular)[0]))
    return seed, out


if __name__ == "__main__":
    which, workers, tasks = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6, int(sys.argv[3]) if len(sys.argv) > 3 else 20
    Z, J, SETS = load(which)
    FOLDS = tuple(KFold(5, shuffle=True, random_state=0).split(Z))
    SETS = {k: v for k, v in SETS.items() if k[1] == "T1"}
    with mp.get_context("fork").Pool(workers) as pool:
        rows = [r for _, out in pool.imap_unordered(one, range(tasks)) for r in out]
    mean = lambda key, arm: np.array([e for k, a, _, e in rows if (k, a) == (key, arm)]).mean()
    print(f"{which}: {tasks} tasks, 5 seeds, T1")
    print(f"  true factors: bias without it minus with it: on {mean('on', 'without') - mean('on', 'with'):+.3f}, off {mean('off', 'without') - mean('off', 'with'):+.3f}; with all of them {mean('on', 'with'):+.3f}")
    base = mean("on", "alone"), mean("off", "alone")
    for kind in ("alone", "few", "all", "all equal", "shuffled", "shuffled equal", "given"):
        on, off = mean("on", kind), mean("off", kind)
        print(f"  {kind:15s} bias on {on:+.3f} off {off:+.3f}   D (removed when on, less when off) {(base[0] - on) - (base[1] - off):+.3f}")
