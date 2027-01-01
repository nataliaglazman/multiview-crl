"""Stage 482: the words of RULES.md, small tables, and the numbers behind the pictures. Reads the group results of both parts; if a gate fails, only the gates are printed.   python answer482.py O"""
import json
import sys
from pathlib import Path

G, NETS = "contrastive + agnostic fine detail", {"g": "contrastive + agnostic fine detail", "c": "contrastive", "e": "autoencoder", "q": "contrastive + fine detail", "r": "autoencoder + fine detail"}
SHORT = {"g": "agnostic fine detail (one copy)", "c": "contrastive", "e": "autoencoder", "q": "contrastive + hand-made detail", "r": "autoencoder + hand-made detail"}
MARKERS = {"ptau217": "p-tau217", "ab42_40": "Abeta42/40", "nfl": "NfL", "tau_ent": "tau, entorhinal", "tau_meta": "tau, meta-temporal"}
FULL = {"ptau217": "plasma p-tau217", "ab42_40": "plasma Abeta42/40", "nfl": "plasma NfL", "tau_ent": "tau PET, entorhinal", "tau_meta": "tau PET, meta-temporal"}
SEVEN = ["grey matter", "ventricle", "lesion load", "hippocampus", "entorhinal thickness", "thalamus", "frontal area"]
MEAN = "mean of the five"


def graph_word(row):
    """RULES.md, A. row: gap [value, low, high], pairs: the new network minus each copy of the other."""
    v, lo, hi = row["gap"]
    word = "BETTER GRAPH" if v >= .05 and lo > 0 and min(row["pairs"]) > 0 else "WORSE GRAPH" if v <= -.05 and hi < 0 and max(row["pairs"]) < 0 else "NO CLEAR DIFFERENCE"
    if word.lower() != row["word"]:
        raise SystemExit(f"stage 331's own word differs: {row['word']}, {word}")
    return word


def two_settings(x, y):
    """RULES.md, C1: 30 and 60 components."""
    real = [v["word"] == "REAL DIFFERENCE" for v in (x, y)]
    if all(real) and x["gap"] * y["gap"] > 0:
        return "REAL DIFFERENCE"
    if any(real):
        return "HANGS ON THE NUMBER OF COMPONENTS"
    return "NO DIFFERENCE THAT COUNTS" if x["word"] == y["word"] == "NO DIFFERENCE THAT COUNTS" else "CAN'T TELL"


def main(O):
    at = lambda f: json.loads((O / f).read_text())  # noqa: E731
    r, b = at("result.json"), at("brain/result.json")
    gates = {"2. stage 433's saved pieces made again": at("control.json")["ok"], "2. stage 434's numbers made again": at("brain/control.json")["ok"], "3. stage 433's gates": r["gates pass"], "3. stage 434's gates": all(b["gates"].values()),
             "4. second program, A and B": at("again.json")["agrees"], "4. second program, C": at("brain/again.json")["ok"]}
    L = ["GATES PASS" if all(gates.values()) else "GATES FAIL: NOTHING MAY BE READ", *(f"  {k}: {'yes' if v else 'NO'}" for k, v in gates.items())]
    if not all(gates.values()):
        (O / "answer.txt").write_text("\n".join(L) + "\n")
        print("\n".join(L), flush=True)
        return
    f1, f3 = lambda v: f"{v[0]:.3f}", lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"  # noqa: E731
    out, gap = {"gates": gates, "words": {}, "gaps": {}}, lambda k: f"{G} - {NETS[k]}"  # noqa: E731
    main_ = b["graphs"]["blood|unseen|main"]

    # the words
    for k in "ce":
        A, B1 = r["graph"]["gaps"][gap(k)], r["read gaps"]["all; raw; side"][gap(k)]
        C, D = b["known"]["main"]["gaps"][f"g - {k}"], b["known"]["double"]["gaps"][f"g - {k}"]
        C2 = main_["gaps"][f"g - {k}"]["share beside the others"]
        out["words"][k] = {"A": graph_word(A["side"]), "A, one scan": graph_word(A["one"]), "B1": B1[MEAN]["word"], "B1, stars": [m for m in MARKERS if B1[m]["word"] == "REAL DIFFERENCE"], "C1": two_settings(C, D), "C2, networks differ": C2["word"]}
        out["gaps"][k] = {"A": A["side"]["gap"], "A, one scan": A["one"]["gap"], "A, each copy": sorted(set(round(x, 4) for x in A["side"]["pairs"])), "B1": B1[MEAN]["gap"], "B1, beyond age and sex": r["read gaps"]["all; base; side"][gap(k)][MEAN]["gap"],
                          "B1, reader fitted on unseen people only": r["read gaps"]["new; raw; side"][gap(k)][MEAN]["gap"], "B1, each marker": {m: B1[m]["gap"] for m in MARKERS},
                          "C1, 30": [C["gap"], C["low"], C["high"]], "C1, 60": [D["gap"], D["low"], D["high"]], "C2": [C2["gap"], C2["low"], C2["high"]]}
    better = [NETS[k] for k in "ce" if out["words"][k]["A"] == "BETTER GRAPH"]
    link = r["links"]["base, new, side"]
    out["linked"] = {k: [m for m in MARKERS if link[NETS[k]][m]["corrected"] < .05] for k in NETS}
    out["linked, site and settings out"] = {k: [m for m in MARKERS if r["links"]["both, new, side"][NETS[k]][m]["corrected"] < .05] for k in NETS}
    out["direct"] = {k: {m: v["word"] for m, v in main_["brain links"][k].items() if "word" in v} for k in NETS}
    out["pairs"] = {k: {p: v["word"] for p, v in main_["pairs"][k].items() if "word" in v} for k in NETS}
    L += ["", "IN ONE LINE: the agnostic code gives better causal graphs than " + " and ".join(better) if better else "IN ONE LINE: a better causal graph is not shown, against either network", ""]
    for k in "ce":
        w, g = out["words"][k], out["gaps"][k]
        L += [f"against the plain {NETS[k]}", f"  A. true links known, both scans: {w['A']}, {f3(g['A'])}; against each copy {g['A, each copy']}; one scan: {w['A, one scan']}, {f3(g['A, one scan'])}",
              f"  B1. five markers read: {w['B1']}, {f3(g['B1'])}; stars: {w['B1, stars'] or 'none'}; beyond age and sex {f3(g['B1, beyond age and sex'])}; reader fitted on unseen people only {f3(g['B1, reader fitted on unseen people only'])}",
              f"  C1. false links left: {w['C1']}, 30 components {f3(g['C1, 30'])}, 60 {f3(g['C1, 60'])}", f"  C2. real graph, share of the markers that the brain explains: {w['C2, networks differ']}, {f3(g['C2'])}"]

    # A
    out["A"] = {}
    L += ["", f"A. F1 of the graphs (measured values {r['graph']['measured values'][0]:.3f})", "network | both scans | its copies | one scan | true links found of 2 | false links | the seven measures read, R2, mean"]
    for k, name in NETS.items():
        s, o = r["graph"]["sets"][name]["side"], r["graph"]["sets"][name]["one"]
        out["A"][k] = {"F1": s["F1"], "copies": s["seeds"][:1] if k == "g" else s["seeds"], "one scan": o["F1"], "found of 2": s["found"], "false": s["false"], "read": s["read"], "link found": s["link found"]}
        L.append(f"{SHORT[k]} | {s['F1'][0]:.3f} [{s['F1'][1]:.3f}, {s['F1'][2]:.3f}] | {', '.join(f'{x:.3f}' for x in out['A'][k]['copies'])} | {o['F1'][0]:.3f} | {s['found']:.2f} | {s['false']:.2f} | {sum(s['read'].values()) / 7:.3f}")
    L += ["true link found, by the measure that causes it: " + ", ".join(SEVEN)] + [f"  {SHORT[k]}: " + " ".join(f"{out['A'][k]['link found'][m]:.2f}" for m in SEVEN) for k in NETS]

    # B
    title = lambda what: f"reader fitted on everyone; {what}; both scans"  # noqa: E731
    itself, beyond = r["read"][title("the marker itself")], r["read"][title("what the code adds to age and sex")]
    out["B"] = {"people": r["people"], "itself": {k: {m: itself[n][m] for m in (*MARKERS, MEAN)} for k, n in (*NETS.items(), ("age and sex", "age and sex"))}, "beyond age and sex": {k: {m: beyond[n][m] for m in (*MARKERS, MEAN)} for k, n in NETS.items()},
                "links": {k: {m: {x: link[n][m][x] for x in ("T", "p", "corrected", "found 4 times in 5")} for m in MARKERS} for k, n in NETS.items()}, "links, site and settings out": {k: {m: r["links"]["both, new, side"][n][m]["corrected"] for m in MARKERS} for k, n in NETS.items()}}
    L += ["", "B1. R2 of each marker in people no network saw: " + ", ".join(MARKERS.values()) + ", mean | mean beyond age and sex"]
    L += [f"  {SHORT.get(k, k)}: " + " ".join(f1(out["B"]["itself"][k][m]) for m in (*MARKERS, MEAN)) + (f" | {f1(out['B']['beyond age and sex'][k][MEAN])}" if k in NETS else "") for k in (*NETS, "age and sex")]
    L += ["B2. linked beyond age and sex: corrected p for the same five markers | with site and settings out"]
    L += [f"  {SHORT[k]}: " + " ".join(f"{out['B']['links'][k][m]['corrected']:.3f}{'*' if m in out['linked'][k] else ''}" for m in MARKERS) + " | " + " ".join(f"{out['B']['links, site and settings out'][k][m]:.3f}{'*' if m in out['linked, site and settings out'][k] else ''}" for m in MARKERS) for k in NETS]

    # C
    left = lambda what, k: float(sum(b["known"][what]["false"][k][0]) / 7)  # noqa: E731
    out["C1"] = {k: [left("main", k), left("double", k)] for k in ("nothing adjusted for", "shuffled block", "u", *NETS, "FreeSurfer", "the measure itself")}
    L += ["", f"C1. false links left beside the code, 30 | 60 components ({b['known']['main']['people']} people)"] + [f"  {SHORT.get(k, {'u': 'untrained'}.get(k, k))}: {v[0]:.2f} | {v[1]:.2f}" for k, v in out["C1"].items()]
    out["C2"] = {"people": main_["people"], "nodes": main_["nodes"], "share of repeats": {k: main_["share of repeats"][k] for k in NETS}, "brain links": {k: main_["brain links"][k] for k in NETS}, "pairs": {k: main_["pairs"][k] for k in NETS}}
    L += [f"C2. the real graph, {main_['people']} unseen people: direct link to the brain (largest p, corrected)"]
    L += [f"  {SHORT[k]}: " + "; ".join(f"{m} {v['largest p']:.2g}, {v['largest p, corrected']:.2g} {v['word']}" for m, v in main_["brain links"][k].items() if "word" in v) for k in NETS]
    L += ["  marker pairs given the brain"] + [f"  {SHORT[k]}: " + "; ".join(f"{p.replace('|', ' - ')} {v['word']}" for p, v in main_["pairs"][k].items() if "word" in v) for k in NETS]

    # D
    out["D"] = {}
    L += ["", "D. share of 400 subsets with a link from the marker to: " + ", ".join(SEVEN)]
    for m, name in FULL.items():
        d = r["nodes"][f"{name}; new; as in the paper"]
        out["D"][m] = {"people": d["people"], "FreeSurfer": d["FreeSurfer"]["share"], **{k: d[n]["share"] for k, n in NETS.items()}, "agreement of the marker's links": {k: d[n]["agreement, the marker's 7"] for k, n in NETS.items()}}
        L += [f"{MARKERS[m]}, {d['people']} people"] + [f"  {SHORT.get(k, k)}: " + " ".join(f"{x:.2f}" for x in out["D"][m][k]) for k in ("FreeSurfer", "g", "c", "e")]
    (O / "answer.json").write_text(json.dumps(out, indent=1))
    (O / "answer.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
