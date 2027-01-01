"""Stage 304, quick check Q (rule in causal/stage304/NOTES.md, written before this code or any result): does the
contrastive code's lesion lead hold when both scans' codes are read side by side? Stage 281's people, measures, folds,
resamples and reader (core281, score281), unchanged. The only new thing is the joined reading. Nothing is trained.

  python both304.py image CACHE.npz --bank2 DIR            # cluster: the scan's 64 components, kept in the job's own /tmp
  python both304.py read PART.npz --table whole|own|wmh --how T1|FLAIR|both --code R|A|image [--image CACHE.npz]
      <stage 281's input flags>                                                                             # cluster
  python both304.py join OUT.json --ref stage281/score.json PART.npz ...                                    # cluster
  python both304.py rule OUT.json [--out TXT]                                                               # PC

Every result is an aggregate over people (R2 and its resamples): no subject ID, no per-person value. The image cache is
per person; it stays in the pod's temporary folder and goes with the pod.
"""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import core281 as C
import score281 as S

HOW = ("T1", "FLAIR", "both")
TABLES = ("whole", "own", "wmh")
CODES = {"R": S.LABS["R"], "A": S.LABS["A"], "image": [S.IMAGE]}
LABELS = CODES["R"] + CODES["A"] + CODES["image"]
LESION, UCD = "ST128SV", "wmh_ucd"
TOL = 0.002  # the gate against stage 281's one-scan reads
FLAGS = ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma", "--mmse",
         "--tables146", "--tables173", "--ashs")


def block(rep, how):
    """One code's columns over the bank's people in order: one scan's, or both scans' side by side."""
    if how == "both":
        return np.hstack([C.bank_rows(rep, 0), C.bank_rows(rep, 1)])
    return C.bank_rows(rep, C.VIEWS.index(how))


def table(name, ids, a):
    """(names, rows, y, cov, resample seed) of one table, built as stage 281 built it."""
    n_train = len(ids[0])
    if name == "wmh":
        import swap_tests as SW

        all_ids = np.concatenate(ids).astype(str)
        values, _, _, _ = S.clinical_labels(a, all_ids, list(ids[0].astype(str)))
        acq = SW.acquisition_table(a.manifest, a.anchors, all_ids)
        ((rows, tracer, _),) = S.groups_of(values, all_ids, acq, [UCD])
        assert not tracer
        y = np.array([[values[s][UCD]] for s in all_ids[rows]], dtype=np.float64)
        return [UCD], rows, y, np.array([acq[s] for s in all_ids[rows]], dtype=np.float64), C.BOOT_SEED
    import adni_anchors as A
    import own_parts as O
    import shared_measures as SM
    import width as W

    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], {s for s in values if s in near})
    y_tr, y_he, _, _ = O.own(x_tr, x_he, 0 if name == "whole" else W.RULE_K)
    return list(names), np.concatenate([rows_tr, n_train + rows_he]), np.vstack([y_tr, y_he]), None, C.BOOT_SEED_FS


def read(reps, rows, n_train, y, cov, seed, how, labels=LABELS):
    """Each code's held-out R2 per measure, on all held-out people and on stage 281's resamples of them."""
    import adni_anchors as A
    import code_to_code as T
    import score260

    predict, folds, held = C.predict_k("wide"), T.fold_list(len(rows)), rows >= n_train
    idx, r2, boot = A.boot_indices(int(held.sum()), seed=seed), [], []
    for label in labels:
        score260.CURRENT["label"] = label
        ys, pred = C.cross_predict(block(reps[label], how)[rows], y, folds, predict, cov)
        r2.append(A.r2(ys[held], pred["kernel"][held]))
        boot.append(A.boot_r2(ys[held], pred["kernel"][held], idx).astype(np.float32))
    return np.array(r2), np.array(boot), int(held.sum())


def image_cmd(a):
    import adni_anchors as A

    np.savez(a.out, **A.image_scores(a.bank2))
    print("IMAGE components computed", flush=True)


def with_image(reps, ids, cache):
    """The image's components as adni_anchors.representations adds them, from the job's cache."""
    with np.load(cache) as s:
        held = np.concatenate([s["ids_val"], s["ids_test"]])
        assert np.array_equal(ids[0], s["ids_train"]) and np.array_equal(ids[1], held)
        reps[S.IMAGE] = ("image", s["train"].shape[2], None, s["train"], np.concatenate([s["val"], s["test"]], axis=1))


def read_cmd(a):
    import adni_anchors as A

    t0 = time.time()
    codes, _ = S.code_paths(a.adni)
    reps, ids = A.representations({k: str(p) for k, p in codes.items()}, {}, [], None)
    if a.code == "image":
        with_image(reps, ids, a.image)
    assert {k: int(v) for k, v in S.export_steps(codes).items()} == {f"Rstop_s{s}": k for s, k in S.STOPS.items()}
    names, rows, y, cov, seed = table(a.table, ids, a)
    t1 = time.time()
    r2, boot, held = read(reps, rows, len(ids[0]), y, cov, seed, a.how, CODES[a.code])
    np.savez(a.out, table=a.table, how=a.how, code=a.code, names=names, r2=r2, boot=boot, held=held, n=len(rows))
    print(f"READ {a.table} {a.how} {a.code}: {len(names)} measures, {len(rows)} people ({held} held out); "
          f"loading {t1 - t0:.0f} s, reading {time.time() - t1:.0f} s", flush=True)


def pick(arr, code):
    return arr[[LABELS.index(x) for x in CODES[code]]]


def summary(parts, readable):
    """One table: per way of reading, each model's R2 (the seeds' median), the difference with its interval, the seeds,
    and the mean over the readable measures. "one" averages the two scans within each seed first, as stage 281 did."""
    ways = {h: (parts[h].r2, parts[h].boot) for h in HOW}
    ways["one"] = tuple((ways["T1"][i].astype(np.float64) + ways["FLAIR"][i]) / 2 for i in (0, 1))
    med, out = {}, {}
    for h, (r2, boot) in ways.items():
        med[h] = {c: (np.median(pick(r2, c), 0), np.median(pick(boot, c), 0)) for c in CODES}
        (r, rb), (a, ab) = med[h]["R"], med[h]["A"]
        lo, hi = np.percentile(rb - ab, [2.5, 97.5], axis=0)
        out[h] = {"R": r.tolist(), "A": a.tolist(), "image": med[h]["image"][0].tolist(), "delta": (r - a).tolist(),
                  "lo": lo.tolist(), "hi": hi.tolist(), "R_seeds": pick(r2, "R").tolist(),
                  "A_seeds": pick(r2, "A").tolist()}
        if readable is not None:
            d = (rb - ab)[:, readable].mean(1)
            out[h]["mean"] = {"R": float(r[readable].mean()), "A": float(a[readable].mean()),
                              "image": float(med[h]["image"][0][readable].mean()),
                              "delta": float((r - a)[readable].mean()), "lo": float(np.percentile(d, 2.5)),
                              "hi": float(np.percentile(d, 97.5)), "measures": int(readable.sum())}
    for c in ("R", "A"):  # what the second scan adds, beyond the average of the two single reads
        g = med["both"][c][1] - med["one"][c][1]
        out[f"gain_{c}"] = {"gain": (med["both"][c][0] - med["one"][c][0]).tolist(),
                            "lo": np.percentile(g, 2.5, axis=0).tolist(), "hi": np.percentile(g, 97.5, axis=0).tolist()}
    return out


def reference(ref):
    """Stage 281's one-scan reads by table and measure, and which FreeSurfer measures its rule called readable."""
    d = json.loads(Path(ref).read_text())
    out = {t: {f["name"]: f for f in d["freesurfer"][t]["features"]} for t in ("whole", "own")}
    out["wmh"] = {f["name"]: f for f in d["clinical"]["features"] if f["name"] == UCD}
    return out


def join(out, ref, paths):
    found, refs = {}, reference(ref)
    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            found[str(d["table"]), str(d["how"]), str(d["code"])] = {k: d[k] for k in ("names", "r2", "boot", "held", "n")}
    assert set(found) == {(t, h, c) for t in TABLES for h in HOW for c in CODES}, "a part is missing"
    result = {}
    for t in TABLES:
        some = found[t, "both", "R"]
        for h in HOW:
            for c in CODES:
                assert all(np.array_equal(found[t, h, c][k], some[k]) for k in ("names", "held", "n"))
        names = [str(x) for x in some["names"]]
        parts = {h: SimpleNamespace(names=names, held=int(some["held"]), n=int(some["n"]), **{
            k: np.concatenate([found[t, h, c][k] for c in CODES]) for k in ("r2", "boot")}) for h in HOW}
        readable = None if t == "wmh" else np.array([refs[t][x]["image_readable_old"] for x in names])
        res = summary(parts, readable)
        miss = [abs(res["one"][k][j] - refs[t][x][k]) for j, x in enumerate(names) for k in ("R", "A", "delta", "lo", "hi")]
        result[t] = {"names": names, "n": parts["both"].n, "held": parts["both"].held, "largest_miss": float(max(miss)),
                     **res}
    Path(out).write_text(json.dumps(result))
    print("JOINED", {t: round(result[t]["largest_miss"], 6) for t in TABLES}, flush=True)


def word(delta, lo, hi, margin=C.MARGIN):
    if delta >= margin and lo > 0:
        return "the lead holds"
    if delta <= -margin and hi < 0:
        return "the lead reverses"
    return "no clear difference"


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    miss = max(d[t]["largest_miss"] for t in TABLES)
    lines = [f"Gate: largest miss against stage 281's one-scan reads {miss:.6f}: {'PASS' if miss <= TOL else 'FAIL, nothing is read'}"]
    if miss <= TOL:
        f3 = lambda x: f"{x:.3f}"
        for t, x, title in (("whole", LESION, "RULE Q, FreeSurfer lesion load"), ("wmh", UCD, "Second measure, UC Davis lesion volume"),
                            ("own", LESION, "Described, lesion load's own part"), ("whole", "ST96SV", "Described, right lateral ventricle")):
            r, j = d[t], d[t]["names"].index(x)
            b = r["both"]
            lines.append(f"{title} ({r['held']} held out): both scans, contrastive {f3(b['R'][j])}, autoencoder {f3(b['A'][j])}, "
                         f"delta {b['delta'][j]:+.3f} [{b['lo'][j]:+.3f}, {b['hi'][j]:+.3f}], image {f3(b['image'][j])}: "
                         f"{word(b['delta'][j], b['lo'][j], b['hi'][j])}")
            for h in ("one", "T1", "FLAIR"):
                q = r[h]
                lines.append(f"    {h:5s} contrastive {f3(q['R'][j])}, autoencoder {f3(q['A'][j])}, delta {q['delta'][j]:+.3f} "
                             f"[{q['lo'][j]:+.3f}, {q['hi'][j]:+.3f}], image {f3(q['image'][j])}")
            lines.append("    seeds, both scans: contrastive " + ", ".join(f3(s[j]) for s in b["R_seeds"]) + "; autoencoder "
                         + ", ".join(f3(s[j]) for s in b["A_seeds"]))
            for c, n in (("R", "contrastive"), ("A", "autoencoder")):
                g = r[f"gain_{c}"]
                lines.append(f"    second scan adds to the {n} code {g['gain'][j]:+.3f} [{g['lo'][j]:+.3f}, {g['hi'][j]:+.3f}]")
        for t in ("whole", "own"):
            for h in ("one", "both"):
                m = d[t][h]["mean"]
                lines.append(f"Described, mean over {m['measures']} readable FreeSurfer measures ({t}), {h}: contrastive {f3(m['R'])}, "
                             f"autoencoder {f3(m['A'])}, delta {m['delta']:+.3f} [{m['lo']:+.3f}, {m['hi']:+.3f}], image {f3(m['image'])}")
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return miss <= TOL


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read")
    r.add_argument("out")
    r.add_argument("--table", choices=TABLES, required=True)
    r.add_argument("--how", choices=HOW, required=True)
    r.add_argument("--code", choices=list(CODES), required=True)
    r.add_argument("--image")
    for flag in FLAGS:
        r.add_argument(flag, required=True)
    i = sub.add_parser("image")
    i.add_argument("out")
    i.add_argument("--bank2", required=True)
    j = sub.add_parser("join")
    j.add_argument("out")
    j.add_argument("--ref", required=True)
    j.add_argument("parts", nargs="+")
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "read":
        read_cmd(a)
    elif a.cmd == "image":
        image_cmd(a)
    elif a.cmd == "join":
        join(a.out, a.ref, a.parts)
    else:
        rule(a.result, a.out)


if __name__ == "__main__":
    main()
