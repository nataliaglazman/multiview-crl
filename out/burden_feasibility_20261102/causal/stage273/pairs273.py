"""Stage 273's check P (post hoc; definitions in causal/stage273/NOTES.md "Check P", written 20 Dec 10:44 before this
code): does removing stage 262's near-twin pairs from the new people move stage 273's memorisation measure?

  python pairs273.py check OUT.json --adni DIR                                   # cluster, CPU: aggregates only
  python pairs273.py read OUT.json --score SCORE --bank BANK [--summary TXT] [--json JSON]   # PC

On the cluster run with PYTHONPATH=<stage273>:<stage260>:<stage222>:<stage262>:<stage244>:.; the PC's read needs
<stage273>:<stage222>. Everything written is a count by location or an agreement over people: no person, pair, row
or ID.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

import score273 as T

NULL_DRAWS, NULL_SEED, REMOVE = 200, 273, 5
GATE_TOL = 1e-6
SMALL = 0.01  # rule P: "not moved" needs every |Δd| below this
EXPECTED = {"held-out–held-out": 3, "train–held-out": 2}  # stage 262 check B's E512 pairs in all three seeds
B_RULES = (("H", "R"), ("R", "E512"))  # rule B: (arm, reference); Δ_B = the reference's median drop − the arm's
PARTS = ("whole", "shared", "own")


# --- the pairs and the removal (cluster) -----------------------------------------------------------------------------


def find_pairs(adni):
    """Stage 262 check B's pairs, through its own code: close (r2/r1 >= 2) in each E512 seed's m, kept if found in all
    three seeds. Returns the pairs (bank positions: training, then validation and test), the bank's IDs in that order
    and the counts by location."""
    import bank262 as B
    import score262 as X

    root = Path(adni)
    keep = X.AP.same_visit_subjects(root / X.MANIFEST, root / X.ANCHORS)
    shared, first, per_seed = None, None, {}
    for s in X.SEEDS:
        stats, pairs, where, ids, _ = B.one(root / X.CODES.format(s), keep)
        if first is None:
            first = (where, ids)
        elif not np.array_equal(ids, first[1]):
            raise SystemExit(f"{X.CODES.format(s)}: its people differ from seed {X.SEEDS[0]}'s")
        per_seed[str(s)] = stats["by_location"]
        shared = pairs if shared is None else shared & pairs
    where, ids = first
    counts = dict(sorted(Counter(B.location(a, b, where) for a, b in shared).items()))
    return shared, ids, {"per_seed": per_seed, "shared": counts}


def removal(pairs, n_train, n_new):
    """New-set positions to drop (each new–new pair's later member, each train–new pair's new member) and the new
    people in no pair (the null's pool)."""
    drop = sorted({max(p) - n_train for p in pairs if max(p) >= n_train})
    in_pair = {i - n_train for p in pairs for i in p if i >= n_train}
    pool = np.array([j for j in range(n_new) if j not in in_pair])
    return np.array(drop, dtype=int), pool


def null_draws(pool, draws=None, k=REMOVE, seed=NULL_SEED):
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(pool, k, replace=False)) for _ in range(NULL_DRAWS if draws is None else draws)]


def bank_ids(path):
    with np.load(path) as d:
        return np.concatenate([d["ids_train"], d["ids_val"], d["ids_test"]]).astype(str)


# --- the measure (cluster) --------------------------------------------------------------------------------------------


def measure(codes, n_train, drop, draws, log=print):
    """Stage 273's memorisation (score273.memorised's route) per side and seed, each part's training agreement as stage
    273 drew it, its new agreement on all new people and without the dropped ones, and the own part's drop for each
    null draw (the training agreement unchanged)."""
    import memorisation as M
    import seeds260

    n_new = next(iter(codes.values()))[1].shape[1]
    labels = M.fold_labels(n_train)
    sides = [s for s in T.MEMORISED if T.labels_of(codes, s)]
    red = seeds260.reduced_codes(codes, sides, n_train)
    keep = np.setdiff1d(np.arange(n_new), drop)
    null_keep = [np.setdiff1d(np.arange(n_new), d) for d in draws]
    out = {}
    for side in sides:
        rows = {T.seed_of(k): r for k, r in red.items() if T.side_of(k) == f"{side}pc{T.REDUCED}"}
        if len(rows) < T.MIN_SEEDS:
            continue
        split = {s: (r[:, :n_train], r[:, n_train:]) for s, r in rows.items()}
        t, out[side] = time.time(), {}
        for seed in split:
            parts, _ = M.decompose(split, seed, labels)
            row = {}
            for name in PARTS:
                a_tr, a_new = M.cross_view(*parts[name])
                a_wo = M.agreement(parts[name][1][:, keep])
                row[name] = {"train": a_tr, "new": a_new, "drop": a_tr - a_new, "new_without": a_wo,
                             "drop_without": a_tr - a_wo}
            own = parts["own"][1]
            row["null_drop"] = [row["own"]["train"] - M.agreement(own[:, k]) for k in null_keep]
            out[side][str(seed)] = row
            o = row["own"]
            log(f"{side} seed {seed}: own {o['train']:.3f} -> {o['new']:.3f} (drop {o['drop']:+.4f}); without the "
                f"pairs {o['new_without']:.3f} (drop {o['drop_without']:+.4f})")
        log(f"check P {side}: {time.time() - t:.0f} s")
    return out


def check(out, adni):
    import seeds260

    path = Path(out)
    if path.exists():
        raise SystemExit(f"{out} exists: refused")
    pairs, ids_b, counts = find_pairs(adni)
    print(f"pairs in all three E512 seeds: {counts['shared']}; per seed {counts['per_seed']}", flush=True)
    found = T.paths(adni)
    codes, missing, (n_train, n_new) = seeds260.load(found)
    if missing:
        raise SystemExit(f"missing exports: {missing}")
    same = bool(np.array_equal(ids_b, bank_ids(found["H_s42"])))
    print(f"check B's codes hold stage 273's people in its order: {same}", flush=True)
    result = {"pairs": counts, "same_people": same, "subjects": {"train": n_train, "new": n_new}}
    if counts["shared"] != EXPECTED or not same:
        path.write_text(json.dumps(result, indent=1))
        raise SystemExit("gate Q fails: nothing measured")
    drop, pool = removal(pairs, n_train, n_new)
    result.update({"removed": int(len(drop)), "pool": int(len(pool)),
                   "null": {"draws": NULL_DRAWS, "seed": NULL_SEED, "remove": REMOVE}})
    print(f"removing {len(drop)} of {n_new} new people; the null draws {REMOVE} of the {len(pool)} in no pair",
          flush=True)
    result["memorisation"] = measure(codes, n_train, drop, null_draws(pool), log=lambda s: print(s, flush=True))
    path.write_text(json.dumps(result, indent=1))
    print(f"CHECK P {out}", flush=True)


# --- the reading (PC) -------------------------------------------------------------------------------------------------


def rows_for(side_rows, key):
    """seed -> the measure's own-part row (training, new, drop, memorised share), with all new people ("with") or
    without the pairs ("without"); the share is memorisation.measure's."""
    out = {}
    for seed, r in side_rows.items():
        o = r["own"]
        new = o["new"] if key == "with" else o["new_without"]
        share = (1 - max(new, 0.0) / o["train"]) if o["train"] > 0.05 else float("nan")
        out[seed] = {"own": {"train": o["train"], "new": new, "drop": o["train"] - new}, "memorised_share": share}
    return out


def gate_g(mem, score):
    """With all new people, the own part's training agreement, new agreement and drop equal stage 273's."""
    worst, bad = 0.0, []
    for side, rows in mem.items():
        for seed, r in rows.items():
            ref = score["memorisation"][side][seed]["own"]
            for k in ("train", "new", "drop"):
                diff = abs(r["own"][k] - ref[k])
                worst = max(worst, diff)
                if diff > GATE_TOL:
                    bad.append(f"{side} s{seed} {k}")
    return {"passes": not bad, "worst": worst, "failed": bad}


def gate_q(res, bank):
    """Check B's counts: the shared pairs, and each E512 seed's own pairs, equal stage 262's bank.json."""
    per_seed_b = {k.split("_s")[1]: v["by_location"] for k, v in bank["codes"].items() if k.startswith("E512_s")}
    ok = (res["pairs"]["shared"] == EXPECTED == bank["shared"]["E512"] and res["pairs"]["per_seed"] == per_seed_b
          and res["same_people"] and res.get("removed") == REMOVE)
    return {"passes": bool(ok), "shared": res["pairs"]["shared"], "per_seed": res["pairs"]["per_seed"],
            "check_b_per_seed": per_seed_b, "same_people": res["same_people"], "removed": res.get("removed")}


def words(mem):
    """Rule M per side (gate A first, as stage 273 reads it) and rule B per pair, with and without the pairs."""
    import memorisation as M

    out = {}
    for key in ("with", "without"):
        rows = {side: rows_for(r, key) for side, r in mem.items()}
        ga = M.gate_a(rows["ae512"], T.D_STAR) if "ae512" in rows else False
        m = {side: M.verdict_m(r, T.D_STAR) if (ga or side == "ae512") else "unresolved" for side, r in rows.items()}
        med = {side: T.median_drop(r) for side, r in rows.items()}
        b = {f"{a}-{ref}": {"delta_b": med[ref] - med[a], "word": T.word_b(med[ref] - med[a])}
             for a, ref in B_RULES if a in med and ref in med}
        out[key] = {"gate_a": bool(ga), "rule_m": m, "median_drop": med, "rule_b": b}
    return out


def nulls(mem):
    """Per side and seed: Δd, the null's Δ (each draw's drop − the drop with all new people) at 5%, 50% and 95%, and
    where the near-twin removal's drop falls among the draws (the share below it, ties counted half)."""
    out = {}
    for side, rows in mem.items():
        out[side] = {}
        for seed, r in rows.items():
            o, null = r["own"], np.asarray(r["null_drop"])
            dd = o["drop_without"] - o["drop"]
            nd = null - o["drop"]
            pct = float((null < o["drop_without"]).mean() + 0.5 * (null == o["drop_without"]).mean())
            out[side][seed] = {"delta_d": dd, "null_p5": float(np.percentile(nd, 5)),
                               "null_p50": float(np.percentile(nd, 50)), "null_p95": float(np.percentile(nd, 95)),
                               "percentile": pct, "inside_null_5_95": bool(np.percentile(nd, 5) <= dd
                                                                           <= np.percentile(nd, 95))}
    return out


def rule_p(deltas, w):
    """Rule P: not moved, slightly or moved."""
    biggest = max(abs(v["delta_d"]) for rows in deltas.values() for v in rows.values())
    changed = [f"rule M {s}: {w['with']['rule_m'][s]} → {w['without']['rule_m'][s]}" for s in w["with"]["rule_m"]
               if w["with"]["rule_m"][s] != w["without"]["rule_m"][s]]
    changed += [f"rule B {k}: {v['word']} → {w['without']['rule_b'][k]['word']}" for k, v in w["with"]["rule_b"].items()
                if v["word"] != w["without"]["rule_b"][k]["word"]]
    if biggest >= T.D_STAR or changed:
        word = "moved"
    elif biggest < SMALL:
        word = "not moved"
    else:
        word = "slightly"
    return {"word": word, "largest_abs_delta_d": biggest, "words_changed": changed}


def read(path, score_path, bank_path, summary_path=None, json_path=None):
    res = json.loads(Path(path).read_text())
    score = json.loads(Path(score_path).read_text())
    bank = json.loads(Path(bank_path).read_text())
    lines = ["Stage 273, check P (post hoc; rules in causal/stage273/NOTES.md \"Check P\"): does removing stage 262's "
             "near-twin pairs move memorisation?"]
    gq = gate_q(res, bank)
    lines.append(f"gate Q (check B's pairs): {'passes' if gq['passes'] else 'FAILS'}: shared {gq['shared']}; per E512 "
                 f"seed {gq['per_seed']} (check B {gq['check_b_per_seed']}); same people {gq['same_people']}; "
                 f"removed {gq['removed']} of {res['subjects']['new']} new people")
    out = {"gate_q": gq}
    if not gq["passes"] or "memorisation" not in res:
        lines.append("NOT READ")
        out["read"] = False
    else:
        mem = res["memorisation"]
        gg = gate_g(mem, score)
        lines.append(f"gate G (all 431 new people reproduce stage 273's score.json within {GATE_TOL:g}): "
                     f"{'passes' if gg['passes'] else 'FAILS'} (largest difference {gg['worst']:.2e})")
        out["gate_g"] = gg
        if not gg["passes"]:
            lines.append("NOT READ")
            out["read"] = False
        else:
            w, deltas = words(mem), nulls(mem)
            p = rule_p(deltas, w)
            out.update({"read": True, "words": w, "deltas": deltas, "rule_p": p})
            lines.append("")
            lines.append("per side and seed: the own part's drop with all new people → without the pairs (Δd); the "
                         "null's Δ at 5–95% (5 random new people in no pair removed, 200 draws); the pairs' drop's "
                         "place among the draws")
            for side, rows in mem.items():
                for seed, r in rows.items():
                    o, d = r["own"], deltas[side][seed]
                    lines.append(f"   {side} s{seed}: {o['drop']:.4f} → {o['drop_without']:.4f} (Δd {d['delta_d']:+.4f}); "
                                 f"null [{d['null_p5']:+.4f}, {d['null_p95']:+.4f}], median {d['null_p50']:+.4f}; "
                                 f"place {d['percentile']:.2f}")
            lines.append("")
            for key in ("with", "without"):
                ww = w[key]
                med = ", ".join(f"{s} {v:.4f}" for s, v in ww["median_drop"].items())
                rm = ", ".join(f"{s} {v}" for s, v in ww["rule_m"].items())
                rb = "; ".join(f"{k} Δ_B {v['delta_b']:+.4f} {v['word']}" for k, v in ww["rule_b"].items())
                lines.append(f"{key} the pairs: median drops {med}")
                lines.append(f"   gate A {'passes' if ww['gate_a'] else 'fails'}; rule M: {rm}")
                lines.append(f"   rule B: {rb}")
            lines.append("")
            lines.append("described, whole and shared parts (drop with → without):")
            for side, rows in mem.items():
                txt = "; ".join(f"s{seed} whole {r['whole']['drop']:+.4f} → {r['whole']['drop_without']:+.4f}, shared "
                                f"{r['shared']['drop']:+.4f} → {r['shared']['drop_without']:+.4f}"
                                for seed, r in rows.items())
                lines.append(f"   {side}: {txt}")
            lines.append("")
            lines.append(f"RULE P: {p['word'].upper()} (largest |Δd| {p['largest_abs_delta_d']:.4f}; words changed: "
                         f"{', '.join(p['words_changed']) or 'none'})")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
    if json_path:
        Path(json_path).write_text(json.dumps(out, indent=1))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("out")
    c.add_argument("--adni", required=True)
    r = sub.add_parser("read")
    r.add_argument("path")
    r.add_argument("--score", required=True)
    r.add_argument("--bank", required=True)
    r.add_argument("--summary")
    r.add_argument("--json")
    a = p.parse_args()
    if a.cmd == "check":
        check(a.out, a.adni)
    else:
        read(a.path, a.score, a.bank, a.summary, a.json)


if __name__ == "__main__":
    main()
