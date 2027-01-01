"""Check returned group means, paired contrasts and decisions. Write the short comparison."""
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
LABELS = {"A": "Autoencoder + fine detail", "C": "Contrastive + fine detail",
          "R": "Contrastive + fine detail + random fours", "M": "Contrastive + fine detail + matched fours"}
COLUMNS = ("faint", "middle", "strong", "own192", "R2", "bias", "gentler")


def check(x, y):
    if not isfinite(x) or not isclose(x, y, abs_tol=1e-10):
        raise ValueError(f"recount failed {x} vs {y}")


def verify(result, original):
    assert result["seeds"] == [42, 1, 2]
    for v, prefix in (("T1", "T1 alone"), ("FLAIR", "FLAIR alone"), ("side", "both scans")):
        d = result["scores"][v]
        for key, row in d.items():
            for metric, block in row.items():
                assert block["lo"] <= block["hi"] and len(block["seeds"]) == 3
                check(block["mean"], mean(block["seeds"]))
                for i, value in enumerate(block["seeds"]):
                    if metric == "faint_minus_strong":
                        check(value, row["faint"]["seeds"][i] - row["strong"]["seeds"][i])
                    elif len(key) == 2:
                        check(value, d[key[0]][metric]["seeds"][i] - d[key[1]][metric]["seeds"][i])
                    elif metric == "own192":
                        check(value, mean(row[m]["seeds"][i] for m in ("strong", "middle", "faint")))
                    elif key in ("C", "A") and metric in ("faint", "own", "R2", "bias", "gentler"):
                        label = "contrastive" if key == "C" else "autoencoder"
                        check(value, original[f"{prefix}, {label} + task"][metric][i])
        for metric in ("faint", "own", "R2", "bias", "gentler"):
            ref = original[f"{prefix}, contrastive + task minus autoencoder + task"][metric]
            for k, x in zip(("mean", "lo", "hi"), ref):
                check(d["CA"][metric][k], x)
    d = result["scores"]["side"]
    spread = result["spread"]
    passed = (all(a < b for a, b in zip(spread["M"], spread["R"]))
              and d["M"]["faint"]["mean"] >= .116 and d["MA"]["faint"]["mean"] >= .020
              and min(d[p]["faint"]["lo"] for p in ("MR", "MC", "MA")) > 0)
    assert passed == result["checks"]["primary"]
    assert result["checks"]["fix"] == (passed and d["MC"]["strong"]["mean"] >= -.010
                                      and max(d[p]["bias"]["hi"] for p in ("MR", "MC")) < 0)
    for pair, arm in (("MA", "autoencoder"), ("MR", "random")):
        z = d[pair]
        increasing = (z["faint"]["mean"] > z["middle"]["mean"] > z["strong"]["mean"]
                      and z["faint_minus_strong"]["lo"] > 0)
        assert result["checks"]["increasing_vs_" + arm] == increasing


def interval(row):
    return f"{row['mean']:+.4f} [{row['lo']:+.4f}, {row['hi']:+.4f}]"


def report(result):
    d = result["scores"]["side"]
    lines = ["# Stage 435. Matching in groups of four", "",
             "Mean of seeds 42, 1 and 2 on the same 272 held-out people. Each code has 512 values per scan. "
             "The first four columns give R² for own variation after removing five common patterns. "
             "The 253 column gives R² on the full measures. Higher R² is better. "
             "The final two columns give remaining bias under two adjustments in the simulations. Lower bias is better.",
             "", "## Both scans", "",
             "| Model | Faint | Middle | Strong | All 192 | Full 253 | Usual bias | Gentler bias |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, label in LABELS.items():
        lines.append("| " + label + " | " + " | ".join(f"{d[k][col]['mean']:.4f}" for col in COLUMNS) + " |")
    lines += ["", "## Matched fours minus each comparison", "",
              "Paired 95% intervals use 1,000 draws of people and training seeds. The last column compares the lead on faint measures with the lead on strong measures.",
              "", "| Comparison | Faint R² | Strong R² | Usual bias | Difference in leads |", "|---|---|---|---|---|"]
    for other in ("R", "C", "A"):
        cells = [interval(d["M"+other][col]) for col in ("faint", "strong", "bias", "faint_minus_strong")]
        lines.append("| " + LABELS[other] + " | " + " | ".join(cells) + " |")
    lines += ["", "## Faint measures", "",
              "| Model | Both, seed 42 | Both, seed 1 | Both, seed 2 | T1 alone, mean | FLAIR alone, mean |",
              "|---|---:|---:|---:|---:|---:|"]
    for k, label in LABELS.items():
        row = d[k]["faint"]["seeds"] + [result["scores"][v][k]["faint"]["mean"] for v in ("T1", "FLAIR")]
        lines.append("| " + label + " | " + " | ".join(f"{x:.4f}" for x in row) + " |")
    lines += ["", "The grouping check compares the variance of ten shared scan patterns within fours with their variance within the batch of 32. "
              f"The ratio averaged {mean(result['spread']['M']):.3f} for matched fours and {mean(result['spread']['R']):.3f} for random fours.",
              "", "See [the rules](NOTES.md) and [the full aggregate results](summary.json)."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    data = json.loads((HERE / "summary.json").read_text())
    verify(data, json.loads((HERE.parent / "stage418/three/back/result.json").read_text()))
    (HERE / "RESULTS.md").write_text(report(data))
    print("Recount passed", data["checks"])
