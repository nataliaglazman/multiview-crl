"""Stage 418, after attempt L (rules: RULES_U.md): the copies of its winning network and its controls, read. Processor only.
  python score418u.py sets|maps|reads|bias|graph|protocol|recount|result O --adni A --old FOLDER_OF_RULES_LOCAL [--aside FOLDER_OF_RULES_S] [--targets FOLDER_OF_RULES_T] [--jobs J]
It may be run again when more networks are there: what is done is kept."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import aside418 as S
import detail192 as F1
import graph418 as G4
import layers409 as L
import levels_real418 as J
import local418 as D
import read384 as Q
import read406 as V
import real_k418 as R
import score418p as P

H, HOWS, SEEDS, END = Path(__file__).resolve().parent, J.HOWS, J.SEEDS, 20000
FILE = "adni_n4_96_codebatch_predict0_{}_c512_20k_j1p5_{}_scanonly_s{}_step{:05d}"
KINDS = {"q": ("aimlocal418_small256w0", "aeenc"), "n": ("aimlocal418_small256w0_nomatch", "aeenc"), "g": ("aimplain418_small256w0", "aeenc"), "r": ("aimlocal418_small256w0", "aerecon"),
         "x": ("aimlocal418_small256w0_mymove", "aeenc"), "i": ("aimlocal418_small256w0_itsmove", "aeenc"), "s": ("aimlocal418_small256w0_shared", "aeenc")}
WORDS = {"c": "usual contrastive", "q": "L2, match and own scan's local detail", "n": "local detail, no match", "g": "match and plain patterns", "r": "autoencoder and local detail", "x": "match and other scan's detail, this move",
         "i": "match and other scan's detail, its move (attempt 24)", "s": "match and the shared part of its own detail (attempt 25)", "e": "autoencoder"}
LINE, EDGE = .015, int(os.environ.get("S418_EDGE", 96))   # voxels along a side; only a test on made-up scans sets it


def found(A):
    """{"q42": file}: the networks that have ended, last step."""
    out = {}
    for k, (tag, loss) in KINDS.items():
        for s in SEEDS:
            f = A / "stage418p/exports" / (FILE.format(tag, loss, s, END) + ".npz")
            if f.exists():
                out[f"{k}{s}"] = f
    return out


def base_file(A, name):
    return A / J.CODES[name[0]][0] / "exports" / J.FILE.format(J.CODES[name[0]][1], name[1:])


def names_of(O):
    return json.loads((O / "names.json").read_text())


def sets_of(O):
    """{name: its blocks}: every set that is read here."""
    new = names_of(O)
    nets, has = new["nets"], lambda b: (O / f"local/gram_{b}.npz").exists()
    out = {n: [n] for n in nets}
    for n in nets:
        out |= {"+".join(b): b for b in ([n, "t128N"], [n, "t256N"]) if has(b[1])}
        out |= {x: [x] for x in (f"{n}P",) if has(x)}
    for s in SEEDS:
        out |= {"+".join(b): b for b in ([f"c{s}", "t256N"],) if has("t256N")}
        out |= {f"{b}{s}": [f"{b}{s}"] for b in "ce"}
        out |= {x: [x] for x in (f"c{s}P", f"c{s}+t128N") if has(x.split("+")[0])}
    for x in new["maps"]:
        out[x] = [x]
    return {n: ([n] if n.count("+") == 0 else n.split("+")) for n in out}


def sets(a):
    O, A = a.o, a.adni
    if not (a.old / "logs/result.done").exists():
        raise SystemExit("the job of RULES_LOCAL.md has not ended well")
    P.link(a.old, O)
    if a.aside and (a.aside / "logs/sets.done").exists():
        for s in SEEDS:
            for b in (f"c{s}P", f"zc{s}"):
                there = O / f"local/gram_{b}.npz"
                if not there.exists():
                    there.symlink_to((a.aside / f"local/gram_{b}.npz").resolve())
    t256 = O / "local/gram_t256N.npz"
    if a.targets and not t256.exists() and (a.targets / f"local/gram_t256Nq.npz").exists():
        t256.symlink_to((a.targets / "local/gram_t256Nq.npz").resolve())
    p, pc, ids = Q.people_of(O, "all"), Q.people_of(O, "cov"), np.load(A / "stage384/ids.npy").astype(str)
    nets, group, keep = found(A), S.info_of(A, ids), {}
    if not all(f"q{s}" in nets for s in SEEDS):
        raise SystemExit("the three copies are not there")
    for n, f in {**nets, **{f"c{s}": base_file(A, f"c{s}") for s in SEEDS}}.items():
        code, who = Q.code_file(f)
        if not np.array_equal(np.concatenate(who), ids) or code.shape != (2, len(ids), 512) or not np.isfinite(code).all():
            raise SystemExit(f"{n}: a code of other people, another size, or not finite")
        keep |= {f"{n}_{v}": code[v][L.N:] for v in range(2)}
        have = lambda b: (O / f"local/gram_{b}.npz").exists()
        if not have(n):
            J.save(O, n, list(code), p)
        if not have(f"z{n}"):
            S.store(O, f"z{n}", list(code), pc.folds, pc.rows, pc.cov)
        if not have(f"{n}P"):
            S.store(O, f"{n}P", [S.average_out(x, group[k], L.N) for x, k in zip(code, ("t1_protocol", "flair_protocol"))], p.folds, p.rows)
    (O / "local/new_people.npz").unlink(missing_ok=True)
    np.savez(O / "local/new_people.npz", **keep)   # one row a person: stays on the cluster
    maps = names_of(O)["maps"] if (O / "names.json").exists() else []
    (O / "names.json").write_text(json.dumps({"nets": sorted(nets), "maps": maps}))
    print("SETS", json.dumps(names_of(O)), flush=True)


# --- the layer of 8 mm cells -----------------------------------------------------------------------------------------


def network(state):
    """The trainer's encoder, built from the saved weights' own sizes."""
    import torch
    from torch import nn

    convs, out = sorted((int(k.split(".")[0]) for k, v in state.items() if k.endswith("weight") and v.ndim == 5)), []
    for i in convs:
        w = state[f"{i}.weight"]
        out += [nn.Conv3d(w.shape[1], w.shape[0], 4, stride=2, padding=1), nn.GELU()]
    if convs != list(range(0, 2 * len(convs), 2)) or any(state[f"{i}.weight"].shape[2:] != (4, 4, 4) for i in convs):
        raise SystemExit("A CHECK FAILS: another network than expected")
    w = state[f"{2 * len(convs) + 1}.weight"]
    net = nn.Sequential(*out, nn.Flatten(), nn.Linear(w.shape[1], w.shape[0]))
    net.load_state_dict(state)
    return net.eval()


def maps(a):
    """The three copies' and the usual networks' 8 mm layer, averaged in stage 212's 256 boxes, as stage 406 did at 1 mm. The code that comes out has to be the saved one."""
    import torch

    O, A, gap = a.o, a.adni, {}
    names = [f"{k}{s}" for k in "qc" for s in SEEDS]
    if all((O / f"local/gram_{n}m.npz").exists() for n in names):
        return
    p, files = Q.people_of(O, "all"), found(A)
    labels = np.load(A / "stage212/parcels212.npz")["GEO256"]
    labels = labels[::96 // EDGE, ::96 // EDGE, ::96 // EDGE]
    if labels.shape != (EDGE,) * 3:
        raise SystemExit("the boxes have another size")
    count, cell, on = labels.max() + 1, np.arange(EDGE) // 4, labels >= 0
    m = EDGE // 4
    at = (cell[:, None, None] * m + cell[None, :, None]) * m + cell[None, None, :]
    share = np.bincount(labels[on].astype(np.int64) * m**3 + at[on], minlength=count * m**3).reshape(count, -1).astype(np.float64)
    share = torch.as_tensor(share / np.maximum(share.sum(1, keepdims=True), 1), dtype=torch.float32)
    scans = [np.concatenate([np.load(A / f"bank_n4_96/{s}_{v}.npy", mmap_mode="r") for s in L.SPLITS]) for v in L.VIEWS]
    for n in names:
        if (O / f"local/gram_{n}m.npz").exists():
            continue
        f = files.get(n) or base_file(A, n)
        run, step = f.stem.rsplit("_step", 1)
        state = torch.load(A / "runs" / run / f"model_{step}.pt", map_location="cpu")["model"]
        code, got = Q.code_file(f)[0], []
        for v, prefix in enumerate(("encoder.net.", "encoder_v1.net.")):
            net, out, mine = network({k.removeprefix(prefix): w for k, w in state.items() if k.startswith(prefix)}), [], []
            with torch.no_grad():
                for i in range(0, len(scans[v]), 16):
                    eight = net[:4](torch.from_numpy(np.asarray(scans[v][i:i + 16], np.float32))[:, None])
                    if eight.shape[2:] != (m,) * 3:
                        raise SystemExit("A CHECK FAILS: the layer has another size")
                    out.append((eight.flatten(2) @ share.T).transpose(1, 2).flatten(1).numpy())
                    mine.append(net[4:](eight).numpy())
            gap[f"{n}_{v}"] = float((np.abs(np.concatenate(mine) - code[v]) / np.maximum(code[v].std(0), 1e-12)).max())
            got.append(np.concatenate(out))
        if not max(gap[f"{n}_{v}"] for v in (0, 1)) <= 1e-2:
            raise SystemExit(f"A CHECK FAILS: {n} gives its saved code only within {gap}")
        J.save(O, f"{n}m", got, p, long=True)
    now = names_of(O)
    now["maps"] = [f"{n}m" for n in names]
    (O / "names.json").write_text(json.dumps(now))
    (O / "maps.json").write_text(json.dumps({"largest gap to the saved codes, of a number's spread": max(gap.values(), default=0.0)}))
    print("MAPS", json.dumps(gap), flush=True)


# --- readings, bias, graphs, protocol --------------------------------------------------------------------------------


def one(O, name, blocks, how):
    """how: a scan type or both; "lesion ..."; "bias"; "cov ..." with the scanner in the model."""
    D.SETS[name] = blocks
    if how == "bias":
        D.bias_one(O, name)
    elif how.startswith("lesion "):
        D.lesion_one(O, name, how[7:])
    else:
        D.read_one(O, name, how)


def cured(O, name, what):
    """The repaired reader: scanner, protocol, mask, age and sex in the model."""
    import cov418 as C

    C.SETS["side"][name] = [name]
    C.bias_one(O / "cov", O, name) if what == "bias" else C.read_one(O / "cov", O, "side", name, what)


def zs(O):
    return [f"z{n}" for n in (*(x for x in names_of(O)["nets"]), *(f"c{s}" for s in SEEDS))]


def reads(a):
    from joblib import Parallel, delayed

    (a.o / "cov/reads").mkdir(parents=True, exist_ok=True)
    todo = sets_of(a.o)
    Parallel(n_jobs=a.jobs)([delayed(one)(a.o, n, b, h) for n, b in todo.items() for h in (*HOWS, *(f"lesion {h}" for h in HOWS))] + [delayed(cured)(a.o, z, h) for z in zs(a.o) for h in HOWS])
    print("READS", 6 * len(todo), flush=True)


def bias(a):
    from joblib import Parallel, delayed

    (a.o / "cov/bias").mkdir(parents=True, exist_ok=True)
    todo = sets_of(a.o)
    Parallel(n_jobs=a.jobs)([delayed(one)(a.o, n, b, "bias") for n, b in todo.items()] + [delayed(cured)(a.o, z, "bias") for z in zs(a.o)])
    print("BIAS", len(todo), flush=True)


GRAPHS = {"usual": "c{}", "L2": "q{}", "usual + 128 local detail": "c{}+t128N", "L2 + 128 local detail": "q{}+t128N"}


def graph(a):
    from joblib import Parallel, delayed

    (a.o / "parts").mkdir(exist_ok=True)
    jobs = [(n.format(s), h) for n in GRAPHS.values() for s in SEEDS for h in G4.HOWS] + [("true", "side")] + [(f"e{s}_X", "side") for s in SEEDS]
    Parallel(n_jobs=a.jobs)(delayed(G4.one)(a.o, a.o, n, h) for n, h in jobs)
    print("DRAWN", len(jobs), flush=True)


def told(x, y, seed=0):
    """local418.tell, but every person's answer, not only the share."""
    import sklearn.metrics as M

    kept, was = {}, M.balanced_accuracy_score
    M.balanced_accuracy_score = lambda t, p: kept.update(t=np.array(t), p=np.array(p)) or was(t, p)
    try:
        said = D.tell(x, y, seed)
    finally:
        M.balanced_accuracy_score = was
    return said, kept["t"], kept["p"]


def protocol(a):
    """How well each scan type's protocol is told from its own code, new people: the reader of the earlier checks, and 1,000 draws of people."""
    import adni_audit as AU
    from joblib import Parallel, delayed

    O, A = a.o, a.adni
    ids = np.load(A / "stage384/ids.npy").astype(str)[L.N:]
    info, _ = AU.subjects(A / "bank_n4_64/manifest.csv", A / "stage105/anchors.csv")
    there, lab = np.array([i in info for i in ids]), {}
    for k, (y, keep) in AU.label_codes(info, ids[there]).items():
        if k in ("t1_protocol", "flair_protocol") and len(keep) >= 2:
            lab[k] = np.full(len(ids), -1)
            lab[k][there] = y
    with np.load(O / "local/new_people.npz") as d:
        x = {k: d[k] for k in d.files}
    jobs = [(n, k, v) for n in [*names_of(O)["nets"], *(f"c{s}" for s in SEEDS)] for v, k in enumerate(("t1_protocol", "flair_protocol")) if k in lab]
    got = Parallel(n_jobs=a.jobs)(delayed(told)(x[f"{n}_{v}"], lab[k]) for n, k, v in jobs)
    out, keep = {}, {}
    rng = np.random.default_rng(418)
    draws = {k: rng.integers((y >= 0).sum(), size=(1000, (y >= 0).sum())) for k, y in lab.items()}
    for (n, k, _), (said, t, q) in zip(jobs, got):
        right = lambda w: np.mean([(q[w][t[w] == c] == c).mean() for c in np.unique(t[w])])
        each = np.array([said, *(right(w) for w in draws[k])])
        if abs(right(np.arange(len(t))) - said) > 1e-12:
            raise SystemExit("A CHECK FAILS: the share is counted differently")
        keep[f"{n}_{k}"], out.setdefault(k, {"people": len(t), "classes": len(np.unique(t)), "sets": {}})["sets"][n] = each, V.ends(each)
    np.savez(O / "protocol.npz", **keep)
    (O / "protocol.json").write_text(json.dumps(out, indent=1))
    print("PROTOCOL", len(jobs), flush=True)


# --- the second program ----------------------------------------------------------------------------------------------


def recount(a):
    from joblib import Parallel, delayed
    import recount418u as N

    (a.o / "again").mkdir(exist_ok=True)
    files = {**{n: f for n, f in found(a.adni).items() if n[0] == "q"}, **{f"c{s}": base_file(a.adni, f"c{s}") for s in SEEDS}}
    Parallel(n_jobs=a.jobs)(delayed(N.count)(a.adni, f, a.o / f"again/{n}.npz") for n, f in files.items())
    print("RECOUNT", len(files), flush=True)


# --- what comes out --------------------------------------------------------------------------------------------------


def word(v, line=LINE):
    return "HELPS" if v[0] >= line and v[1] > 0 else "DOES NOT HELP" if v[0] < line else "CAN'T TELL"


def result(a):
    import all371 as X

    O, A, now, main = a.o, a.adni, names_of(a.o), X.weights(X.COUNTS)
    todo, nets = sets_of(O), now["nets"]
    raw = {n: dict(np.load(O / f"bias/{n}_0_side.npz")) for n in todo}
    read = {(n, h): 1 - np.load(O / f"reads/{n}_{h}.npy") for n in todo for h in HOWS}
    volume = {(n, h): 1 - np.load(O / f"reads/wmh_{n}_{h}.npy")[:, 0] for n in todo for h in HOWS}
    price = np.load(A / "stage384/bias/Rc_0_side.npz")["price"]
    far = {"studies": max(float(np.abs(x["price"] - price).max()) for x in raw.values()), "maps": json.loads((O / "maps.json").read_text())}
    before = json.loads((A / "stage418q/result.json").read_text())["networks"]["p2_42_20000"]
    far["seed 42 again"] = [abs(float(read["q42", "side"][0, :253] @ main) - before["whole, side"]), abs(float(raw["q42"]["usual"][0] @ main) - before["bias, usual"])]
    if far["studies"] > 1e-9 or max(far["seed 42 again"]) > 1e-9 or not all(np.isfinite(x).all() for x in (*read.values(), *volume.values())) or not all(np.isfinite(x[k]).all() for x in raw.values() for k in ("bias", "usual")):
        raise SystemExit(f"A CHECK FAILS: {far}")
    faint, kinds = json.loads((H / "groups419.json").read_text())["groups"]["faint"], R.tissue()
    lesion, zero, ten = (np.array(X.NAMES) == D.LESION).astype(float), np.zeros(253), np.zeros(10)
    columns = {"whole": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "own, faint third": np.r_[zero, np.isin(X.NAMES, faint) / len(faint), ten], "lesion load, T1": np.r_[lesion, zero, ten],
               **{f"whole, {k}": np.r_[v, zero, ten] for k, v in kinds.items()}, **{f"own, {k}": np.r_[zero, v, ten] for k, v in kinds.items()}}
    cols = [*columns, "lesion volume, FLAIR"]
    r = lambda n, c="whole", h="side": volume[n, h] if c == "lesion volume, FLAIR" else read[n, h] @ columns[c]
    b = lambda n, how="usual": raw[n][how] @ main
    f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"

    def apart(one_, other, seeds):
        """one_ and other: names with {} for the seed. Above 0: the first is better."""
        over = lambda f: V.ends(J.drawn(np.stack([f(one_.format(s)) - f(other.format(s)) for s in seeds])) if len(seeds) > 1 else f(one_.format(seeds[0])) - f(other.format(seeds[0])))
        return {c: over(lambda n: r(n, c)) for c in cols} | {f"whole, {h}": over(lambda n: r(n, "whole", h)) for h in HOWS[:2]} | {"less bias by": over(lambda n: -b(n)), "gentler": over(lambda n: -b(n, "bias"))}

    has, all3, solo = lambda n: n in todo, SEEDS, (42,)
    out, lines = {"checks": far, "words": {}, "apart": {}, "sets": {}}, [json.dumps(far), ""]
    ask = {"L2 against the usual network, three copies": ("q{}", "c{}", all3), "the same, seeds 1 and 2 alone": ("q{}", "c{}", SEEDS[1:])}
    for x, y in (("q", "g"), ("q", "n"), ("q", "r"), ("g", "c"), ("n", "c"), ("r", "e"), ("x", "c"), ("i", "c"), ("x", "q"), ("i", "q"), ("s", "c"), ("s", "q"), ("i", "s")):
        if has(f"{x}42") and has(f"{y}42"):
            ask[f"{WORDS[x]} against {WORDS[y]}, seed 42"] = (f"{x}{{}}", f"{y}{{}}", solo)
    beside = {"L2 against usual + 128 local detail": ("q{}", "c{}+t128N"), "L2 against usual + 256 local detail": ("q{}", "c{}+t256N"), "L2 + 256 local detail against usual + 256": ("q{}+t256N", "c{}+t256N"), "L2 + 256 local detail against L2": ("q{}+t256N", "q{}"),
              "L2 against usual, each protocol's average out": ("q{}P", "c{}P"), "8 mm layer: L2 against usual": ("q{}m", "c{}m"), "L2: 8 mm layer against code": ("q{}m", "q{}"), "usual: 8 mm layer against code": ("c{}m", "c{}")}
    ask |= {k: (x, y, all3) for k, (x, y) in beside.items() if has(x.format(1)) and has(y.format(1))}
    for k, (x, y, seeds) in ask.items():
        v = out["apart"][k] = apart(x, y, seeds)
        lines.append(f"{k}: R2 {f3(v['whole'])}; less bias by {f3(v['less bias by'])}; gentler {f3(v['gentler'])}; own {f3(v['own'])}; faint {f3(v['own, faint third'])}; lesion T1 {f3(v['lesion load, T1'])}; FLAIR {f3(v['lesion volume, FLAIR'])}")
    first = out["apart"]["L2 against the usual network, three copies"]
    say = {"L2, readings, three copies": word(first["whole"]), "L2, bias, three copies": J.word(first["less bias by"])}
    if has("g42"):
        d, g = out["apart"][f"{WORDS['q']} against {WORDS['g']}, seed 42"]["whole"], out["apart"][f"{WORDS['g']} against {WORDS['c']}, seed 42"]["whole"]
        say["plain patterns"] = "LOCAL DETAIL MATTERS" if d[0] >= LINE and d[1] > 0 else "ANY PATTERNS DO IT" if g[0] >= LINE and g[1] > 0 and d[0] < LINE else "CAN'T TELL"
    if has("r42"):
        d = out["apart"][f"{WORDS['q']} against {WORDS['r']}, seed 42"]["whole"]
        say["autoencoder"] = "AN EDGE FOR CONTRASTIVE HERE" if d[0] >= LINE and d[1] > 0 else "NO CLEAR DIFFERENCE"
    said, each = json.loads((O / "protocol.json").read_text()), np.load(O / "protocol.npz")
    for k in "xis":
        if has(f"{k}42"):
            v = out["apart"][f"{WORDS[k]} against {WORDS['c']}, seed 42"]
            say[f"{WORDS[k]}, readings"], say[f"{WORDS[k]}, bias"] = word(v["whole"]), J.word(v["less bias by"])
            for q, short in (("t1_protocol", "T1"), ("flair_protocol", "FLAIR")):
                d = out["apart"][f"{WORDS[k]}: {short} protocol told less often than from L2's code"] = V.ends(each[f"q42_{q}"] - each[f"{k}42_{q}"])
                lines.append(f"{WORDS[k]}: {short} protocol told less often than from L2's code by {f3(d)}")
                if short == "T1":
                    say[f"{WORDS[k]}, style"] = "KEEPS STYLE OUT BETTER" if d[0] >= .05 and d[1] > 0 else "NOT SHOWN"
    lines += [""] + [f"{k}: {w}" for k, w in say.items()]
    out["words"] = say
    lines += ["", "set | bias usual | gentler | R2 whole, own, own faint third, lesion load T1, lesion volume FLAIR, each from T1, FLAIR, both"]
    five = cols[:4] + cols[-1:]
    for n in todo:
        x = out["sets"][n] = {f"{c}, {h}": float(r(n, c, h)[0]) for c in cols for h in HOWS} | {"bias, usual": float(b(n)[0]), "bias, gentler": float(b(n, "bias")[0])}
        lines.append(f"{n} | {x['bias, usual']:.3f} | {x['bias, gentler']:.3f} | " + " | ".join(", ".join(f"{x[f'{c}, {h}']:.3f}" for h in HOWS) for c in five))
    lines += ["", "by kind of measure, L2 against the usual network, three copies: whole / own"] + [f"{k}: {f3(first[f'whole, {k}'])} / {f3(first[f'own, {k}'])}" for k in kinds]
    half = {}
    for k, runs in {"usual contrastive": [f"c{s}" for s in SEEDS], "L2": [f"q{s}" for s in SEEDS], "512 local detail alone": ["t512N"], "8 mm layer, L2": [f"q{s}m" for s in SEEDS], "8 mm layer, usual": [f"c{s}m" for s in SEEDS],
                    **{WORDS[k]: [f"{k}42"] for k in "ngrxis" if has(f"{k}42")}}.items():
        if all((O / f"bias/{n}_0_side.npz").exists() for n in runs):
            half[k] = S.halved(O, A, [O / f"bias/{n}_0_side.npz" for n in runs])
    out["measures with half of the bias gone, of 245"] = half
    lines += ["", "measures whose bias is at least halved, of 245 (the middle run; each run)"] + [f"{k}: {v[0]}; {v[1:]}" for k, v in half.items()]
    cov = {(n, h): 1 - np.load(O / f"cov/reads/side_z{n}_{h}.npy") for n in [*nets, *(f"c{s}" for s in SEEDS)] for h in HOWS}
    cob = {n: dict(np.load(O / f"cov/bias/z{n}.npz")) for n in [*nets, *(f"c{s}" for s in SEEDS)]}
    pair = lambda f: V.ends(J.drawn(np.stack([f(f"q{s}") - f(f"c{s}") for s in SEEDS])))
    out["scanner, protocol, mask, age and sex in the model"] = w = {"R2": pair(lambda n: cov[n, "side"] @ columns["whole"]), "own": pair(lambda n: cov[n, "side"] @ columns["own"]), "less bias by": pair(lambda n: -cob[n]["usual"] @ main), "gentler": pair(lambda n: -cob[n]["bias"] @ main),
                                                                   "sets": {n: [float(cov[n, "side"][0] @ columns["whole"]), float(cob[n]["usual"][0] @ main), float(cob[n]["bias"][0] @ main)] for n in cob}}
    lines += ["", "scanner, protocol, mask, age and sex in the model (repaired reader), L2 against the usual network, three copies: " + "; ".join(f"{k} {f3(v)}" for k, v in w.items() if k != "sets"), "  " + "; ".join(f"{n} R2 {v[0]:.3f}, bias {v[1]:.3f}, gentler {v[2]:.3f}" for n, v in w["sets"].items())]
    out["protocol"] = said
    lines += ["", "protocol told from a scan type's own code, new people, balanced accuracy"] + [f"{k}, {v['classes']} classes, {v['people']} people: " + "; ".join(f"{n} {x[0]:.2f}" for n, x in v["sets"].items()) for k, v in said.items()]
    part = {tuple(f.stem.rsplit("_", 1)): dict(np.load(f)) for f in (O / "parts").glob("*.npz")}
    get = lambda n, h, k="score": (get(n, "T1", k) + get(n, "FLAIR", k)) / 2 if h == "one" else np.stack([part[GRAPHS[n].format(s), h][k] for s in SEEDS])
    old = json.loads((A / "stage418graph/result.json").read_text())
    true, useless = float(part["true", "side"]["score"][0]), float(np.mean([part[f"e{s}_X", "side"]["score"][0] for s in SEEDS]))
    again = max(abs(true - old["measured values"]), abs(useless - old["shuffled"]), *(abs(float(get("usual", h)[:, 0].mean()) - old["sets"][f"contrastive, {h}"]["F1"]) for h in ("one", "side")))
    if again > 1e-9:
        raise SystemExit(f"A CHECK FAILS: the usual network's graphs come out {again:.1e} away")
    out["graphs"] = {"measured values": true, "shuffled": useless, "again": again, "sets": {}, "apart": {}}
    lines += ["", f"causal graphs, F1 of brain-table links; measured values {true:.3f}, shuffled {useless:.3f}"]
    for x, y in (("L2", "usual"), ("L2", "usual + 128 local detail"), ("L2 + 128 local detail", "L2")):
        v = {h: G4.ends(get(x, h) - get(y, h)) for h in ("one", "side")}
        out["graphs"]["apart"][f"{x} against {y}"] = {**v, "each seed": {h: (get(x, h) - get(y, h))[:, 0].tolist() for h in v}, **({"word": {h: G4.word(e) for h, e in v.items()}} if y == "usual" else {})}
        lines.append(f"{x} against {y}: " + "; ".join(f"{'one scan' if h == 'one' else 'both'} {G4.word(e) + ' ' if y == 'usual' else ''}{f3(e)}" for h, e in v.items()))
    for n in GRAPHS:
        for h in ("one", "side"):
            v = out["graphs"]["sets"][f"{n}, {h}"] = {"F1": float(get(n, h)[:, 0].mean()), "found": float(get(n, h, "hits").mean()), "false": float(get(n, h, "false").mean())}
            lines.append(f"  {n}, {'one scan' if h == 'one' else 'both'}: F1 {v['F1']:.3f}, true links found {v['found']:.2f} of 2, false {v['false']:.2f}")
    import recount418u as N

    agree = N.compare(O, {k: out["apart"]["L2 against the usual network, three copies"][k] for k in ("whole", "less bias by", "gentler")})
    out["second program"] = agree
    lines += ["", f"second program: {json.dumps(agree)}"]
    for s in SEEDS:
        f = A / f"stage418p/curves/2{s}.json"
        if f.exists():
            d = json.loads(f.read_text())
            lines.append(f"L2 seed {s}, right partner in new people by step: " + ", ".join(f"{x['step']} {x['matched']:.2f}" for x in d["curve"]))
    for k, arm in (("i", 11), ("s", 12)):
        f = A / f"stage418p/curves/{arm}42.json"
        if f.exists():
            lines += ["", f"{WORDS[k]}, the second task's error on unmoved scans, 1 = no better than their average:", *(f"  {x}" for x in json.loads(f.read_text())["second task on unmoved scans"])]
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nRESULT DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("sets", "maps", "reads", "bias", "graph", "protocol", "recount", "result"))
    q.add_argument("o", type=Path)
    for f in ("--adni", "--old", "--aside", "--targets"):
        q.add_argument(f, type=Path)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    D.K.free()
    a.o.mkdir(parents=True, exist_ok=True)
    import score418u  # so that workers load these functions by name

    getattr(score418u, a.what)(a)
