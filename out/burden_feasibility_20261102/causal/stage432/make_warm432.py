"""Makes warm.py here from stage 301's trainer (74919e5963e4). Every change is an exact replacement that must match once.   python make_warm432.py
One option is added, --recon-other: each scan type's code must draw the OTHER scan type of the same person, unmoved, instead of its own. Without it the trainer is stage 301's."""
import hashlib
from pathlib import Path

here = Path(__file__).resolve().parent
s = (here.parent / "stage301/warm.py").read_text()
assert hashlib.sha256(s.encode()).hexdigest()[:12] == "74919e5963e4"
CHANGES = [
    ("def heldout_recon(model, pool, recon, bank, units, device, batch=32):", "def heldout_recon(model, pool, recon, bank, units, device, batch=32, other=False):"),
    ("                float(recon_loss(recon[v](code[v * b : (v + 1) * b]), x[v * b : (v + 1) * b, :1])) for v in range(2)",
     "                float(recon_loss(recon[v](code[v * b : (v + 1) * b]), x[drawn(v, other) * b : (drawn(v, other) + 1) * b, :1])) for v in range(2)"),
    ("def recon_loss(rebuilt, x):", 'def drawn(view, other):\n    """The scan type that this scan type\'s code must draw (stage 432): itself, or the other one."""\n    return 1 - view if other else view\n\n\ndef recon_loss(rebuilt, x):'),
    ('    p.add_argument(\n        "--backbone",\n        choices=("recipe", "ae"),',
     '    p.add_argument(\n        "--recon-other",\n        action="store_true",\n        help="Each scan type\'s code draws the other scan type of the same person (stage 432; needs --recon-only)",\n    )\n    p.add_argument(\n        "--backbone",\n        choices=("recipe", "ae"),'),
    ("    if a.recon_only:  # stage 222 A\n        if a.recon_weight not in", '    if a.recon_other and not a.recon_only:  # stage 432\n        raise ValueError("--recon-other needs --recon-only")\n    if a.recon_only:  # stage 222 A\n        if a.recon_weight not in'),
    ("    parameters = [q for q in model.parameters() if q.requires_grad]\n    if recon is not None:",
     '    if a.recon_other:\n        print("stage 432: each scan type\'s code draws the other scan type of the same person, unmoved", flush=True)\n    parameters = [q for q in model.parameters() if q.requires_grad]\n    if recon is not None:'),
    ('heldout_recon(model, pool, recon, test, units, a.device)', 'heldout_recon(model, pool, recon, test, units, a.device, other=a.recon_other)'),
    ("recon_loss(recon[v](code[v * b : (v + 1) * b, :units]), clean[v * b : (v + 1) * b, :1]) for v in range(2)",
     "recon_loss(recon[v](code[v * b : (v + 1) * b, :units]), clean[drawn(v, a.recon_other) * b : (drawn(v, a.recon_other) + 1) * b, :1]) for v in range(2)"),
]
for old, new in CHANGES:
    assert s.count(old) == 1, (s.count(old), old)
    s = s.replace(old, new)
(here / "warm.py").write_text(s)
print("warm.py", hashlib.sha256(s.encode()).hexdigest()[:12])
