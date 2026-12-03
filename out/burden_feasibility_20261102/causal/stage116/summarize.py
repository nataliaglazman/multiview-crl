"""Stage 116's rule C (HANDOFF section 6): per group, the share of codes complete by stage 96's kernel readout (both kernel
values at least .40 in both views); consistent at 80% or more, inconsistent at 60% or less, otherwise unresolved.

    python summarize.py STAGE116_DIR
"""

import json
import sys
from pathlib import Path

GROUPS = [("main10", "main bank, 10 units, code batches (references: stages 85, 97)"),
          ("mainuni10", "main bank, 10 units, no code batches (stage 85 F10uni)"),
          ("quarter8", "quarter bank, 8 units (stage 87 S8cb)"),
          ("quarter10", "quarter bank, 10 units (stage 87)"),
          ("quarter11", "quarter bank, 11 units (stage 92 A)"),
          ("drawn13", "drawn bank, 13 units (stage 85 D13cb)"),
          ("main8recipe", "main bank, 8 units, the recipe (matched width)"),
          ("main8aninfonce", "main bank, 8 units, AnInfoNCE (stage 100)"),
          ("main8plain", "main bank, 8 units, plain InfoNCE (stage 110)"),
          ("main8euc", "main bank, 8 units, Euclidean loss E (stage 111)"),
          ("main8plaineuc", "main bank, 8 units, Euclidean loss EP, plain batches (stage 111)"),
          ("drawn12", "drawn bank, 12 units (stage 79)"),
          ("drawn14", "drawn bank, 14 units (stage 79)"),
          ("drawn16", "drawn bank, 16 units (stage 79)")]


def verdict(k, n):
    if n == 3:  # the extension's three-code groups: 3 of 3 consistent, 1 or fewer inconsistent
        return "consistent" if k == 3 else "inconsistent" if k <= 1 else "unresolved"
    return "consistent" if k >= 0.8 * n else "inconsistent" if k <= 0.6 * n else "unresolved"


def main(folder):
    folder = Path(folder)
    print("== Stage 116: the harder banks' codes read non-linearly (stage 96's kernel readout: complete when the own "
          "parts' last value and the ventricle-burden worst direction are both >= .40 by kernel ridge, in both views)")
    for name, title in GROUPS:
        path = folder / f"{name}.json"
        if not path.exists():
            print(f"\n{title}: not measured")
            continue
        rows = json.loads(path.read_text())
        n = len(rows)
        k = sum(r["holds_kernel"] for r in rows.values())
        lin = sum(r["holds_linear"] for r in rows.values())
        lows = [min(min(r[v]["kernel"]) for v in ("T1", "FLAIR")) for r in rows.values()]
        print(f"\n{title}: complete (kernel) {k} of {n} -> {verdict(k, n)}; linear {lin} of {n}; weakest kernel value "
              f"per code {min(lows):.2f}-{max(lows):.2f}")
        for label, r in rows.items():
            print(f"   {label:16s} kernel last {r['T1']['kernel'][0]:.2f}/{r['FLAIR']['kernel'][0]:.2f} pair "
                  f"{r['T1']['kernel'][1]:.2f}/{r['FLAIR']['kernel'][1]:.2f} {'complete' if r['holds_kernel'] else 'not'}"
                  f" | linear last {r['T1']['linear'][0]:.2f}/{r['FLAIR']['linear'][0]:.2f} pair "
                  f"{r['T1']['linear'][1]:.2f}/{r['FLAIR']['linear'][1]:.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
