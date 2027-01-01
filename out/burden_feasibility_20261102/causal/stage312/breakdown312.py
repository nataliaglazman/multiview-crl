"""Stage 312 (rules in causal/stage312/NOTES.md, written before this code or any result): which model reads each brain feature
better, the missing parts. Stage 304's reader (both304.py), unchanged, on the 64-unit codes, and on stage 281's labels that are not
FreeSurfer's with one scan and with both, at 512, 256, 128 and 64 units. Nothing is trained. Group results only: no subject ID, no
per-person value.

  python breakdown312.py read OUT_DIR --procs N <stage 281's input flags>      # cluster: OUT_DIR/parts, first.json, result.json
  python breakdown312.py rule RESULT.json [--out TXT]
"""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import both304 as B
import core281 as C
import score281 as S
import widths304 as W

WIDTHS = (512, 256, 128, 64)
STOPS = {512: S.STOPS, **W.STEPS, 64: {42: 8000, 1: 12000, 2: 10000}}  # stage 272's and stage 288's stopping points
LABS = B.CODES["R"] + B.CODES["A"]  # both304's six labels: the same model and seed at every width
FS = ("whole", "own")
LEADING = (15, 30, 60, 120)  # the addition in NOTES.md: a 512-unit code cut to its leading patterns
TYPES = Path(__file__).resolve().parent / "types.json"  # each FreeSurfer measure's type (stage 309's breakdown)
ONE_SCAN_GATE = (B.UCD, "centiloid", "diagnosis", "fa", "age")  # 512 units, one scan: re-read only to check against stage 281
PEOPLE = (1121, 431)
G = SimpleNamespace()  # what the forked workers read


def code_paths(root, w):
    if w == 512:
        return S.code_paths(root)[0]
    if w in W.STEPS:
        return W.code_paths(root, w)
    root = Path(root)
    out = {f"Rstop_s{s}": root / "stage288/exports_ckpt" / W.RUN.format(w=w, s=s, k=k // 1000) for s, k in STOPS[w].items()}
    out.update({f"ae512_s{s}": root / "stage175" / f"ae96_u{w}_s{s}" / "trained.npz" for s in STOPS[w]})
    return out


def load(root):
    """width -> stage 304's representations, all on the same people in the same order."""
    import adni_anchors as A

    saved = json.loads((Path(root) / "stage288/score.json").read_text())["stops"]
    assert all(saved[f"{w}_{s}"] == k for w in (128, 64) for s, k in STOPS[w].items()), "not stage 288's stopping steps"
    codes, ids = {}, None
    for w in WIDTHS:
        paths = code_paths(root, w)
        assert S.export_steps(paths) == {f"Rstop_s{s}": k for s, k in STOPS[w].items()}, (w, "wrong step")
        codes[w], got = A.representations({k: str(p) for k, p in paths.items()}, {}, [], None)
        assert set(codes[w]) == set(LABS) and all(int(r[1]) == w for r in codes[w].values()), (w, "wrong width")
        ids = got if ids is None else ids
        assert all(np.array_equal(x, y) for x, y in zip(ids, got)), (w, "other people")
    assert (len(ids[0]), len(ids[1])) == PEOPLE
    return codes, ids


def tables(ids, a):
    """name -> (labels, rows, y, covariates, resample seed): FreeSurfer's two tables, then stage 281's groups of other labels
    (score281.clinical's, unchanged), each named by its first label. Also each label's family."""
    import new_labels as NL
    import swap_tests as SW

    out, people, n_train = {t: B.table(t, ids, a) for t in FS}, np.concatenate(ids).astype(str), len(ids[0])
    values, family, tracer, _ = S.clinical_labels(a, people, list(ids[0].astype(str)))
    acq = SW.acquisition_table(a.manifest, a.anchors, people)
    for rows, needs_tracer, ts in S.groups_of(values, people, acq, sorted(family)):
        if len(rows) < C.MIN_PEOPLE or int((rows >= n_train).sum()) < C.MIN_HELD:
            continue
        sub = people[rows]
        y = np.array([[values[s][t] for t in ts] for s in sub], dtype=np.float64)
        cov = np.array([acq[s] for s in sub], dtype=np.float64)
        if needs_tracer:
            cov = np.column_stack([cov, [NL.tracer_onehot(tracer, s) for s in sub]])
        out[ts[0]] = (list(ts), rows, y, cov, C.BOOT_SEED)
    return out, {t: family[t] for t in family}


def leading(rep, k):
    """A code with only its leading k principal patterns, per scan, put back into its own units, so the reader sees the same
    distances minus the rest (units standardized and patterns fitted on the training people)."""
    train, held = [], []
    for v in range(len(C.VIEWS)):
        x, z = (np.asarray(rep[i][v], dtype=np.float64) for i in (3, 4))
        mean, sd = x.mean(0), x.std(0) + 1e-12
        x, z = (x - mean) / sd, (z - mean) / sd
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        keep = vt[:k].T @ vt[:k]
        train.append(x @ keep)
        held.append(z @ keep)
    return (rep[0], rep[1], rep[2], np.stack(train), np.stack(held))


def directions(rep):
    """How many directions each scan's code uses on the new people: the trainer's effective rank, which is the participation ratio
    of the standardized code's covariance (the squared sum of its eigenvalues over the sum of their squares)."""
    out = []
    for v in range(len(C.VIEWS)):
        z = np.asarray(rep[4][v], dtype=np.float64)
        s = np.linalg.svd((z - z.mean(0)) / (z.std(0) + 1e-8), compute_uv=False) ** 2
        out.append(float(s.sum() ** 2 / (s**2).sum()))
    return out


def plan(tabs):
    """Every read, as (width, table, way, code). First: the 64-unit FreeSurfer part, the checks, the 512-unit codes cut to their
    leading patterns, and the UC Davis volume."""
    first = [("gate", t, c) for t in FS for c in ("R", "A")]
    first += [(f"lead{k}", "whole", "both", lab) for k in LEADING for lab in LABS]
    first += [(64, t, h, lab) for t in FS for h in B.HOW for lab in LABS]
    rest = []
    for t, tab in tabs.items():
        if t in FS:
            continue
        for w in WIDTHS:
            for h in B.HOW:
                if w == 512 and h != "both" and not set(tab[0]) & set(ONE_SCAN_GATE):
                    continue
                (first if B.UCD in tab[0] else rest).extend((w, t, h, lab) for lab in LABS)
    size = lambda k: (len(tabs[k[1]][1]), k[0], k[2] == "both")
    return first, sorted(rest, key=lambda k: (k[0] != 64, k[0] != 512, tuple(-x for x in size(k))))


def part(task):
    return G.parts / ("_".join(str(x) for x in task) + (".json" if task[0] == "gate" else ".npz"))


def one(task):
    import score260

    out, t0 = part(task), time.time()
    if out.exists():
        return task, 0.0
    score260.RECORD.clear()  # its tally of settings is per grid, and a worker reads with both grids
    if task[0] == "gate":  # stage 288's own reader settings (core281's old grid), one scan, 64 units
        _, t, c = task
        names, rows, y, _, seed = G.tabs[t]
        res = C.read_group(G.codes[64], rows, G.n_train, y, C.predict_k("old"), labels=B.CODES[c], boot_seed=seed)
        out.write_text(json.dumps({"table": t, "code": c, "M": S.m_of(res, B.CODES[c], G.readable[t])}))
        return task, time.time() - t0
    w, t, h, lab = task
    names, rows, y, cov, seed = G.tabs[t]
    codes = {lab: leading(G.codes[512][lab], int(w[4:]))} if isinstance(w, str) else G.codes[w]
    r2, boot, held = B.read(codes, rows, G.n_train, y, cov, seed, h, [lab])
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, names=names, r2=r2[0], boot=boot[0], held=held, n=len(rows))
    tmp.replace(out)
    return task, time.time() - t0


# --- joining the parts ------------------------------------------------------------------------------------------------


def get(w, t, h):
    """{"R": (r2 (seeds, m), boot (seeds, resamples, m)), "A": ...}, the labels and the counts of one table, width and way."""
    out, meta = {}, None
    for c in ("R", "A"):
        got = []
        for lab in B.CODES[c]:
            with np.load(part((w, t, h, lab))) as d:
                got.append({k: d[k] for k in ("names", "r2", "boot", "held", "n")})
        for g in got:
            meta = g if meta is None else meta
            assert all(np.array_equal(g[k], meta[k]) for k in ("names", "held", "n")), (w, t, h, c)
        out[c] = np.array([g["r2"] for g in got]), np.array([g["boot"] for g in got])
    return out, [str(x) for x in meta["names"]], int(meta["n"]), int(meta["held"])


def lead(ways, readable=None):
    """both304.summary's numbers for one way of reading: each model (the seeds' median), the difference and its interval."""
    (r, rb), (a, ab) = ((np.median(x, 0), np.median(b, 0)) for x, b in (ways["R"], ways["A"]))
    lo, hi = np.percentile(rb - ab, [2.5, 97.5], axis=0)
    out = {"R": r.tolist(), "A": a.tolist(), "delta": (r - a).tolist(), "lo": lo.tolist(), "hi": hi.tolist(),
           "R_seeds": ways["R"][0].tolist(), "A_seeds": ways["A"][0].tolist()}
    if readable is not None:
        d = (rb - ab)[:, readable].mean(1)
        out["mean"] = {"R": float(r[readable].mean()), "A": float(a[readable].mean()), "delta": float((r - a)[readable].mean()),
                       "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "measures": int(readable.sum())}
    return out


def table_result(w, t, readable=None):
    got = {h: get(w, t, h) for h in B.HOW if all(part((w, t, h, lab)).exists() for lab in LABS)}
    _, names, n, held = got["both"]
    out = {"names": names, "n": n, "held": held, **{h: lead(g[0], readable) for h, g in got.items()}}
    if len(got) == 3:  # stage 281's one scan: the two single reads averaged within each seed
        t1, fl = got["T1"][0], got["FLAIR"][0]
        out["one"] = lead({c: tuple((t1[c][i].astype(np.float64) + fl[c][i]) / 2 for i in (0, 1)) for c in ("R", "A")}, readable)
    return out


def middle(ways, c, js):
    """One model's score averaged over the labels js: the seeds' median, and the same on every resample."""
    r2, boot = ways[c]
    return float(np.median(r2, 0)[js].mean()), np.median(boot[:, :, js].astype(np.float64), 0).mean(1)


def change(new, old, js):
    """Each model's score on the labels js minus its score in `old`, on the same resamples of the same people."""
    out = {}
    for c in ("R", "A"):
        (p, b), (q, d) = (middle(x, c, js) for x in (new, old))
        out[c] = [p - q, *(float(x) for x in np.percentile(b - d, [2.5, 97.5]))]
    return out


def stage304(adni, w, h):
    """Stage 304's own reads of FreeSurfer's whole table at 512 units (quick check Q's parts) and 256 or 128 (check W's)."""
    out = {}
    for c in ("R", "A"):
        with np.load(Path(adni) / "stage304" / (f"quick/parts/whole_{h}_{c}.npz" if w == 512 else f"widths/parts/w{w}_whole_{h}_{c}.npz")) as d:
            out[c], names = (d["r2"], d["boot"]), [str(x) for x in d["names"]]
    return out, names


def by_type(adni):
    """Each model's own score, by type of FreeSurfer measure: at every width, with one scan and both, and against 512 units; then
    the 512-unit codes cut to their leading patterns against the full ones (the addition in NOTES.md)."""
    names = [str(x) for x in G.tabs["whole"][0]]
    wide = {}
    for w in WIDTHS:
        got = {}
        for h in B.HOW:
            got[h], have = get(w, "whole", h)[:2] if w == 64 else stage304(adni, w, h)
            assert have == names
        got["one"] = {c: tuple((got["T1"][c][i].astype(np.float64) + got["FLAIR"][c][i]) / 2 for i in (0, 1)) for c in ("R", "A")}
        wide[w] = got
    types = {t: [names.index(x) for x in xs] for t, xs in json.loads(TYPES.read_text()).items()}
    assert sum(len(js) for js in types.values()) == len(names)

    def cell(ways, old, js):
        (r, rb), (a, ab) = (middle(ways, c, js) for c in ("R", "A"))
        return {"R": r, "A": a, "lead": [r - a, *(float(x) for x in np.percentile(rb - ab, [2.5, 97.5]))], "change": change(ways, old, js),
                "runs": {c: ways[c][0][:, js].mean(1).tolist() for c in ("R", "A")}}

    out = {t: {h: {str(w): cell(wide[w][h], wide[512][h], js) for w in WIDTHS} for h in ("both", "one", "T1", "FLAIR")} for t, js in types.items()}
    cut = {k: get(f"lead{k}", "whole", "both")[0] for k in LEADING}
    return out, {t: {str(k): cell(cut[k], wide[512]["both"], js) for k in LEADING} for t, js in types.items()}


def join(adni, tabs, family, everything):
    adni = Path(adni)
    read = lambda p: json.loads((adni / p).read_text())
    ref281, ref288 = B.reference(adni / "stage281/score.json"), read("stage288/score.json")["anatomy"]
    clin281 = {f["name"]: f for f in read("stage281/score.json")["clinical"]["features"]}
    ref304 = read("stage304/widths/result.json")
    keys = ("R", "A", "delta", "lo", "hi")
    out = {"gate": {}, "64": {t: table_result(64, t, G.readable[t]) for t in FS}, "family": family, "labels": {}}
    out["gate"]["averages at 64 units, stage 288"] = max(
        abs(json.loads(part(("gate", t, c)).read_text())["M"] - ref288[t]["M"][f"{W.FAMILY[c]}64"]["heldout"]["point"])
        for t in FS for c in ("R", "A"))
    ucd = next(t for t in tabs if B.UCD in tabs[t][0])
    for t in (tabs if everything else [ucd]):
        if t not in FS:
            out["labels"][t] = {str(w): table_result(w, t) for w in WIDTHS}
    one = [abs(r["512"]["one"][k][j] - clin281[x][k]) for r in out["labels"].values() if "one" in r["512"]
           for j, x in enumerate(r["512"]["names"]) for k in keys]
    out["gate"]["one scan at 512 units, stage 281"] = max(one)
    out["one_scan_gate_labels"] = len(one) // len(keys)
    out["gate"]["UC Davis volume, both scans, stage 304"] = max(
        abs(out["labels"][ucd][str(w)]["both"][k][0] - ref304[str(w)]["wmh"]["both"][k][0]) for w in (512, 256, 128) for k in keys)
    new, names, _, _ = get(64, "whole", "both")
    old, names304 = stage304(adni, 128, "both")
    assert names == names304
    out["change"] = {B.LESION: change(new, old, [names.index(B.LESION)]), B.UCD: change(get(64, ucd, "both")[0], get(128, ucd, "both")[0], [0])}
    out["types"], out["leading"] = by_type(adni)
    out["directions"] = {str(w): {lab: directions(r) for lab, r in G.codes[w].items()} for w in WIDTHS}
    assert len(ref281["whole"]) == len(names)
    return out


def read_cmd(a):
    out_dir, t0 = Path(a.out), time.time()
    G.parts = out_dir / "parts"
    G.parts.mkdir(parents=True, exist_ok=True)
    G.codes, ids = load(a.adni)
    G.tabs, family = tables(ids, a)
    G.n_train = len(ids[0])
    G.readable = {t: W.readable_of(Path(a.adni) / "stage281/score.json", t, G.tabs[t][0]) for t in FS}
    first, rest = plan(G.tabs)
    others = sum(len(x[0]) for t, x in G.tabs.items() if t not in FS)
    print(f"loaded: {len(G.tabs) - 2} groups with {others} other labels; {len(first)} first reads, {len(rest)} more; {time.time() - t0:.0f} s", flush=True)
    left, took = len(first), []
    with mp.get_context("fork").Pool(a.procs) as pool:
        for i, (task, s) in enumerate(pool.imap_unordered(one, first + rest, chunksize=1)):
            took.append(s)
            left -= task in set(first)
            if left == 0:
                left = -1
                (out_dir / "first.json").write_text(json.dumps(join(a.adni, G.tabs, family, False)))
                print(f"FIRST part joined; {time.time() - t0:.0f} s", flush=True)
            if (i + 1) % 100 == 0:
                print(f"{i + 1} of {len(first) + len(rest)} reads; {np.mean(took):.1f} s a read; {time.time() - t0:.0f} s", flush=True)
    (out_dir / "result.json").write_text(json.dumps(join(a.adni, G.tabs, family, True)))
    print(f"RESULT joined; {time.time() - t0:.0f} s", flush=True)


# --- the rules --------------------------------------------------------------------------------------------------------


def falls(x):
    return "keeps falling" if x[0] <= -C.MARGIN and x[2] < 0 else "no clear fall"


def clear(r):
    """Clear leads for the contrastive code and for the autoencoder: .05 or more, the interval clear of 0."""
    d, lo, hi = (np.array(r[k]) for k in ("delta", "lo", "hi"))
    return int(((d >= C.MARGIN) & (lo > 0)).sum()), int(((d <= -C.MARGIN) & (hi < 0)).sum())


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    iv = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    good = max(d["gate"].values()) <= B.TOL
    lines = [f"Check, {k}: largest miss {v:.6f}" for k, v in d["gate"].items()]
    lines.append(f"CHECKS {'PASS' if good else 'FAIL, nothing is read'} (one scan at 512 units checked on {d['one_scan_gate_labels']} labels)")
    if good:
        ucd = next(t for t, r in d["labels"].items() if B.UCD in r["64"]["names"])
        for title, r, x in (("RULE 1, FreeSurfer lesion load", d["64"]["whole"], B.LESION), ("Second measure, UC Davis volume", d["labels"][ucd]["64"], B.UCD)):
            j = r["names"].index(x)
            for h in ("both", "one"):
                q = r[h]
                word = ": " + B.word(q["delta"][j], q["lo"][j], q["hi"][j]) if h == "both" else ""
                lines.append(f"{title}, 64 units, {h}: contrastive {q['R'][j]:.3f}, autoencoder {q['A'][j]:.3f}, {iv([q[k][j] for k in ('delta', 'lo', 'hi')])}{word}")
            lines.append("    seeds, both: contrastive " + ", ".join(f"{s[j]:.3f}" for s in r["both"]["R_seeds"]) + "; autoencoder "
                         + ", ".join(f"{s[j]:.3f}" for s in r["both"]["A_seeds"]))
        for title, x in (("RULE 2, lesion load", B.LESION), ("Second measure, UC Davis volume", B.UCD)):
            c = d["change"][x]
            lines.append(f"{title}, 64 minus 128 units, both: contrastive {iv(c['R'])}: {falls(c['R'])}; autoencoder {iv(c['A'])}: {falls(c['A'])}")
        for t in FS:
            for h in ("both", "one"):
                q = d["64"][t][h]
                m = q["mean"]
                lines.append(f"Described, FreeSurfer {t}, 64 units, {h}: clear leads {clear(q)[0]} to {clear(q)[1]} of {len(q['R'])}; mean over "
                             f"{m['measures']} measures {m['R']:.3f} / {m['A']:.3f}, {iv([m[k] for k in ('delta', 'lo', 'hi')])}")
        for w in WIDTHS:
            for h in ("both", "one"):
                rs = [r[str(w)] for r in d["labels"].values() if h in r[str(w)]]
                n = sum(len(r["names"]) for r in rs)
                if rs:
                    lines.append(f"Described, other labels, {w} units, {h}: clear leads {sum(clear(r[h])[0] for r in rs)} to {sum(clear(r[h])[1] for r in rs)} of {n}")
        mid = lambda w, c: float(np.median([np.mean(d["directions"][str(w)][lab]) for lab in B.CODES[c]]))
        lines.append("ADDITION, used directions (new people): " + "; ".join(f"{n} " + ", ".join(f"{mid(w, c):.1f} at {w}" for w in WIDTHS) for c, n in (("R", "contrastive"), ("A", "autoencoder"))))
        for k in LEADING:
            lines.append(f"ADDITION, 512-unit codes, leading {k} patterns minus the full code, both scans: " + "; ".join(
                f"{t} {iv(x[str(k)]['change']['R'])} / {iv(x[str(k)]['change']['A'])}" for t, x in d["leading"].items()))
        for t, x in d["types"].items():
            for h in ("both", "one"):
                lines.append(f"ADDITION, {t}, {h}, own scores at " + ", ".join(f"{w}: {x[h][str(w)]['R']:.3f} / {x[h][str(w)]['A']:.3f}" for w in WIDTHS)
                             + f"; 64 minus 512: {iv(x[h]['64']['change']['R'])} / {iv(x[h]['64']['change']['A'])}")
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return good


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read")
    r.add_argument("out")
    r.add_argument("--procs", type=int, required=True)
    for flag in B.FLAGS:
        r.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    a = p.parse_args()
    read_cmd(a) if a.cmd == "read" else rule(a.result, a.out)


if __name__ == "__main__":
    main()
