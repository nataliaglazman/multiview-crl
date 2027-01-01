"""The spot's own part by training step, every finished network (described; asked for by the coordinator, 29 Dec 04:27 GMT). Reads scores.json and rival.json only."""
import json
from pathlib import Path

S, STEPS = Path(__file__).resolve().parent, (2000, 4000, 8000, 12000, 16000, 20000)
d, v = json.loads((S / "scores.json").read_text()), json.loads((S / "rival.json").read_text())
i = d["names"].index("spot")
lines = ["the spot's own part, R2 in 1,000 new people, T1 / FLAIR", "network | " + " | ".join(f"{t:,}" for t in STEPS)]
for k, r in d["runs"].items():
    lines.append(f"{k} | " + " | ".join(f"{r[f'step {t}']['T1'][i]:.2f} / {r[f'step {t}']['FLAIR'][i]:.2f}" for t in STEPS))
for k in ("128 patterns", "512 patterns"):
    lines.append(f"no network, the {k.split()[0]} main patterns of the scans as drawn | {v['reads'][k]['T1'][i]:.2f} / {v['reads'][k]['FLAIR'][i]:.2f}")
(S / "steps.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
