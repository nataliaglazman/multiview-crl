"""Stage 123's reading (rules in HANDOFF section 6, written 4 Dec about 11:35, before any result): rules I
(completeness), S (style) and E (the effect's bias as an adjustment set), the reconstruction codes against the
contrastive codes at the same width and seeds, then what is described.

Inputs in STAGE_DIR, from score.sh: detect.json (the linear hold rule), a.json (stage 96's kernel readout: holds_kernel),
style.json (style_audit.py), tabular_rbf.json (effects, rbf learner) and tabular_rbfdecoder.json (discovery, rbf decoder).

    python summary.py STAGE_DIR
"""

import json
import statistics
import sys
from pathlib import Path

VIEWS = ("T1", "FLAIR")
STYLE = ("gain", "bias", "noise")
AE = "ssl_ae_recon_restail_t104_causal_nofield_fixedpos"
C = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1"
ARMS = (  # (reconstruction label, contrastive label, width, seeds, reconstruction run prefix, contrastive run prefix)
    ("ae8", "c8", 8, range(6, 16), f"{AE}_c8_20k_a100", f"{C}_c8_20k_a100"),
    ("ae10", "p10", 10, range(66, 76), f"{AE}_c10_20k_a100", f"{C}_c10_20k_a100"),
)


def rule_i(gaps):
    """gaps: per width, contrastive - reconstruction complete codes (of 10)."""
    if all(g >= 3 for g in gaps):
        return "the contrastive code identifies the causes more often"
    if all(abs(g) <= 1 for g in gaps):
        return "no difference"
    return "unresolved"


def rule_s(medians):
    if all(m >= 0.30 for m in medians):
        return "reconstruction keeps each view's style"
    if all(m <= 0.10 for m in medians):
        return "it drops style too"
    return "unresolved"


def rule_e(differences):
    """differences: per width and view, reconstruction - contrastive mean effect bias."""
    if all(d >= 0.02 for d in differences):
        return "the contrastive code is the better adjustment set"
    if all(abs(d) <= 0.01 for d in differences):
        return "no difference"
    return "unresolved"


def style_excess(row):
    """The largest own-style R2 above the other view's at the same latent, over both views (ridge on the code)."""
    return max(o - n for view in ("t1", "flair") for o, n in zip(row["read"][view]["code"]["own"],
                                                                  row["read"][view]["code"]["other"]))


def read(stage):
    stage = Path(stage)
    load = lambda name: json.loads((stage / name).read_text())  # noqa: E731
    detect, kernel, style = load("detect.json")["rows"], load("a.json"), load("style.json")
    rbf, decoder = load("tabular_rbf.json")["summary"], load("tabular_rbfdecoder.json")["summary"]
    lines = ["== Stage 123: a reconstruction code against the contrastive code at the same width and seeds, synthetic main bank",
             "   the recipe's encoder in both; reconstruction trains one decoder per view, contrastive is the recipe; T1 / FLAIR"]
    gaps, medians, differences, result = [], [], [], {}

    lines.append("\n-- Rule I, identification: complete codes (stage 96's kernel readout) of 10")
    for ae, ref, width, seeds, _, _ in ARMS:
        k_ae = sum(bool(kernel[f"{ae}_s{s}"]["holds_kernel"]) for s in seeds)
        k_ref = sum(bool(kernel[f"{ref}_s{s}"]["holds_kernel"]) for s in seeds)
        lin_ae = sum(bool(detect[f"{ae}_s{s}"]["holds"]) for s in seeds)
        lin_ref = sum(bool(detect[f"{ref}_s{s}"]["holds"]) for s in seeds)
        gaps.append(k_ref - k_ae)
        lines.append(f"  {width} units: reconstruction {k_ae}, contrastive {k_ref} (linear hold rule, described: "
                     f"{lin_ae} and {lin_ref})")
    result["I"] = rule_i(gaps)
    lines.append(f"rule I: {result['I']}")

    lines.append("\n-- Rule S, style: per code the largest own-style R² above the other view's; median per arm")
    for ae, ref, width, seeds, ae_prefix, ref_prefix in ARMS:
        values = [style_excess(style[f"{ae_prefix}_s{s}"]) for s in seeds]
        refs = [style_excess(style[f"{ref_prefix}_s{s}"]) for s in seeds]
        medians.append(statistics.median(values))
        lines.append(f"  {width} units: reconstruction median {medians[-1]:.2f} (range {min(values):.2f} to "
                     f"{max(values):.2f}); contrastive median {statistics.median(refs):.2f} (described)")
    result["S"] = rule_s(medians)
    lines.append(f"rule S: {result['S']}")

    lines.append("\n-- Rule E, adjustment: mean effect bias over the 10 codes (rbf learner), reconstruction − contrastive")
    for ae, ref, width, seeds, _, _ in ARMS:
        cells = []
        for v in VIEWS:
            b_ae = statistics.mean(rbf[f"{ae}_s{s} / {v}"]["bias"] for s in seeds)
            b_ref = statistics.mean(rbf[f"{ref}_s{s} / {v}"]["bias"] for s in seeds)
            differences.append(b_ae - b_ref)
            cells.append(f"{v} {b_ae:.3f} against {b_ref:.3f} ({b_ae - b_ref:+.3f})")
        lines.append(f"  {width} units: " + "; ".join(cells))
    result["E"] = rule_e(differences)
    lines.append(f"rule E: {result['E']}")
    if "tabular" in rbf:
        lines.append(f"  for scale: tabular covariates alone {rbf['tabular']['bias']:.3f}, the true factors "
                     f"{rbf.get('oracle factors', {}).get('bias', float('nan')):.3f}")

    lines.append("\n-- Described: image–tabular discovery F1 (rbf decoder), mean over the 10 codes")
    for ae, ref, width, seeds, _, _ in ARMS:
        f = {lab: [statistics.mean(decoder[f"{lab}_s{s} / {v}"]["image_tabular_f1"] for s in seeds) for v in VIEWS]
             for lab in (ae, ref)}
        lines.append(f"  {width} units: reconstruction {f[ae][0]:.3f} / {f[ae][1]:.3f}, contrastive "
                     f"{f[ref][0]:.3f} / {f[ref][1]:.3f}")
    lines.append("\n-- Described: seed by seed (kernel last value T1 / FLAIR; complete?)")
    for ae, ref, width, seeds, _, _ in ARMS:
        for s in seeds:
            cells = []
            for lab in (ae, ref):
                k = kernel[f"{lab}_s{s}"]
                cells.append(f"{lab} {k['T1']['kernel'][0]:+.2f} / {k['FLAIR']['kernel'][0]:+.2f} "
                             f"{'complete' if k['holds_kernel'] else 'incomplete'}")
            lines.append(f"  s{s:<3d} " + " | ".join(cells))
    result.update({"gaps": gaps, "style_medians": medians, "bias_differences": differences})
    return result, "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(read(sys.argv[1])[1], end="")
