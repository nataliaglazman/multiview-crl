"""Only render independently verified group results."""
import json
from pathlib import Path
import sys


def report(source, destination):
    d = json.loads((source / "result.json").read_text())
    label = (source / "recount.txt").read_text().splitlines()[-1]
    expected = "EDGE_AT_1MM" if d["edge_1mm"] else "NO_EDGE_ESTABLISHED_AT_1MM"
    if label != expected:
        raise ValueError("no verified decision")
    decision = "The 1 mm comparison passed." if d["edge_1mm"] else "The 1 mm comparison did not establish the planned advantage."
    lines = ["# Stage 470 – 1 mm results", "", "**" + decision + "**",
             "", "The main score is R² on the 253 own parts, what remains after subtracting five common patterns. Scores average three starts. Both scans were used. The 95% intervals resample people and starts together.",
             "", "| Outcome | Contrastive | Autoencoder | Local only | Over autoencoder | Over local only |",
             "|---|---:|---:|---:|---:|---:|"]
    def gap(x):
        l, h = x["interval"]
        return f"{x['lead']:+.4f} [{l:+.4f}, {h:+.4f}]"
    for suffix,title in [("own|all","All own parts"),("own|faint","Faintest 64 own parts"),("whole|all","Whole measures"),("bias|all","Bias, gentler"),("usual|all","Bias, usual")]:
        a,b = [d["comparisons"][f"{k}|side|{suffix}"] for k in ("auto","local")]
        i,j = ("second","first") if suffix in ("bias|all","usual|all") else ("first","second")
        lines.append(f"| {title} | {a[i]:.4f} | {a[j]:.4f} | {b[j]:.4f} | {gap(a)} | {gap(b)} |")
    lines.extend(["","A positive difference favours contrastive. Bias is the absolute bias left in simulated treatment studies, so its sign is reversed for the difference.",
                  "", "The [rule](NOTES.md) requires at least .015 over the matched autoencoder on own parts, a positive lower bound, all three starts positive and a positive mean over local alone. The same 272 people have been scored repeatedly. [Comparison at 2 mm](../stage462/RESULTS.md) · [Recount](back/recount.txt) · [All group results](back/result.json)"])
    temp = destination.with_suffix(".new")
    temp.write_text("\n".join(lines)+"\n")
    temp.replace(destination)


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
