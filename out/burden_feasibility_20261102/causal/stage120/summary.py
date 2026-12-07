"""Stage 120's reading (rules in HANDOFF section 6, written 4 Dec about 10:00, before any result): precondition C
(training converged), rule M (MMSE under the kernel test) and rule L (NfL under the linear test), then, described,
every link frequency beside the 16^3 baseline's, the training and the reconstruction.

Link frequency f: the share of stage 115b's 50 subsamples in which the image block is adjacent to the variable. The
rules read all subjects with background knowledge on.

    python summary.py FOLDER   (FOLDER holds graphs.csv, training.json and images/summary.json)
"""

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference" / "ae16_graphs.csv"  # the stage 115b follow-up's 16^3 baseline (aggregates)
REFERENCE_IMAGES = HERE.parent / "stage115b_autoencoder_images" / "out" / "summary.json"
VIEWS = ("T1", "FLAIR")
FACTORS = ("age", "male", "education", "apoe4", "ptau217", "ab42_40", "nfl", "gfap", "mmse")
NAMES = {"male": "sex", "apoe4": "APOE4", "ptau217": "p-tau217", "ab42_40": "Aβ42/40", "nfl": "NfL", "gfap": "GFAP",
         "mmse": "MMSE"}
COLUMNS = ("autoencoder", "untrained_autoencoder", "contrastive_chart", "untrained_contrastive_control")


def load(path):
    """(subset, view, test, graph, factor) -> {column: f}."""
    with open(path, newline="") as stream:
        return {(r["subset"], r["view"], r["test"], r["graph"], r["factor"]): {c: float(r[c]) for c in COLUMNS}
                for r in csv.DictReader(stream)}


def rule_m(d):
    if all(x >= 0.30 for x in d):
        return "the chart's MMSE link survives a full-resolution baseline"
    if all(x <= 0.10 for x in d):
        return "the edge was resolution: a full-resolution reconstruction links MMSE as often"
    return "unresolved"


def rule_l(f):
    """f: per view, the larger of the trained and untrained 64^3 autoencoders' NfL link frequency."""
    if any(x >= 0.40 for x in f):
        return "stands: a linear NfL link is not specific to contrastive training"
    if all(x <= 0.20 for x in f):
        return "loses this baseline's support"
    return "unresolved"


def pair(values):
    return " / ".join(f"{v:.2f}" for v in values)


def read(folder, reference=REFERENCE):
    folder = Path(folder)
    new, old = load(folder / "graphs.csv"), load(reference)
    training = json.loads((folder / "training.json").read_text())
    lines = ["== Stage 120: a full-resolution (64³) reconstruction baseline in stage 115b's biomarker graph",
             "   f = share of 50 subsamples in which the image block links the variable; T1 / FLAIR"]

    flags = []
    lines.append("\n-- Precondition C, training converged (stops on the 50-epoch rule before the cap)")
    for view in ("t1", "flair"):
        m = training["views"][view]
        ok = m.get("stopped") == "patience"
        flags.append(ok)
        lines.append(f"  {view.upper()}: best epoch {m['epoch']} of {m.get('epochs_run', '?')} run, validation loss "
                     f"{m['validation_loss']:.4f}, stopped on {m.get('stopped', '?')}: {'holds' if ok else 'NOT CONVERGED'}")
    converged = all(flags)
    note = "" if converged else " (flagged: not converged)"

    key = lambda view, test, factor, subset="all": (subset, view, test, "knowledge", factor)  # noqa: E731
    d = [new[key(v, "kernel", "mmse")]["contrastive_chart"] - new[key(v, "kernel", "mmse")]["autoencoder"]
         for v in VIEWS]
    old_d = [old[key(v, "kernel", "mmse")]["contrastive_chart"] - old[key(v, "kernel", "mmse")]["autoencoder"]
             for v in VIEWS]
    lines.append("\n-- Rule M, MMSE under the kernel test (all subjects, background knowledge on)")
    lines.append(f"  chart {pair(new[key(v, 'kernel', 'mmse')]['contrastive_chart'] for v in VIEWS)}; 64³ autoencoder "
                 f"{pair(new[key(v, 'kernel', 'mmse')]['autoencoder'] for v in VIEWS)}; d = {pair(d)} "
                 f"(against the 16³ baseline d was {pair(old_d)})")
    lines.append(f"rule M: {rule_m(d)}{note}")

    nfl = [max(new[key(v, "linear", "nfl")][c] for c in ("autoencoder", "untrained_autoencoder")) for v in VIEWS]
    lines.append("\n-- Rule L, NfL under the linear test (all subjects, background knowledge on)")
    lines.append(f"  64³ autoencoder {pair(new[key(v, 'linear', 'nfl')]['autoencoder'] for v in VIEWS)}, untrained "
                 f"{pair(new[key(v, 'linear', 'nfl')]['untrained_autoencoder'] for v in VIEWS)}; the larger per view "
                 f"{pair(nfl)} (16³: {pair(old[key(v, 'linear', 'nfl')]['autoencoder'] for v in VIEWS)}, untrained "
                 f"{pair(old[key(v, 'linear', 'nfl')]['untrained_autoencoder'] for v in VIEWS)})")
    lines.append(f"rule L: {rule_l(nfl)}{note}")

    same = all(abs(new[k][c] - old[k][c]) < 1e-9 for k in new for c in COLUMNS[2:])
    lines.append("\n-- Described: link frequencies, background knowledge on "
                 + ("(the chart's columns match the 16³ comparison's exactly)" if same
                    else "(WARNING: the chart's columns differ from the 16³ comparison's)"))
    heads = ("64³ AE", "untrained", "16³ AE", "untrained", "chart", "untrained chart")
    for subset in ("all", "heldout"):
        for test in ("kernel", "linear"):
            lines.append(f"\n  {subset} subjects, {test} test")
            lines.append("  " + f"{'':10s}" + "".join(f"{h:>16s}" for h in heads))
            for factor in FACTORS:
                cells = [new[key(v, test, factor, subset)]["autoencoder"] for v in VIEWS], \
                    [new[key(v, test, factor, subset)]["untrained_autoencoder"] for v in VIEWS], \
                    [old[key(v, test, factor, subset)]["autoencoder"] for v in VIEWS], \
                    [old[key(v, test, factor, subset)]["untrained_autoencoder"] for v in VIEWS], \
                    [new[key(v, test, factor, subset)]["contrastive_chart"] for v in VIEWS], \
                    [new[key(v, test, factor, subset)]["untrained_contrastive_control"] for v in VIEWS]
                lines.append("  " + f"{NAMES.get(factor, factor):10s}" + "".join(f"{pair(c):>16s}" for c in cells))
    plain = max(abs(new[(s, v, t, "plain", f)][c] - new[(s, v, t, "knowledge", f)][c])
                for (s, v, t, g, f) in new for c in COLUMNS)
    lines.append(f"\n  background knowledge changes any cell by at most {plain:.2f}")

    images = folder / "images" / "summary.json"
    if images.exists():
        s = json.loads(images.read_text())
        lines.append("\n-- Described: reconstruction on the held-out subjects (median R² inside the brain)")
        lines.append(f"  64³ autoencoder: {pair(s['test_r2_inside_brain'][v]['p50'] for v in ('t1', 'flair'))} at 64³, "
                     f"{pair(s['test_r2_at_16'][v]['p50'] for v in ('t1', 'flair'))} averaged to 16³")
        if REFERENCE_IMAGES.exists():
            r = json.loads(REFERENCE_IMAGES.read_text())
            lines.append(f"  16³ autoencoder: {pair(r['test_r2_inside_brain'][v]['p50'] for v in ('t1', 'flair'))} at 16³")
    return {"converged": converged, "d": d, "nfl": nfl, "m": rule_m(d), "l": rule_l(nfl)}, "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(read(sys.argv[1])[1], end="")
