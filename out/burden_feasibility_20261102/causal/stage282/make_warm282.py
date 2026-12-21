"""Reproducibly extend the checked stage 267 trainer with a weight-only branch."""
import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "stage267" / "warm.py"
SOURCE_SHA = "cee2a4d38d0211402616841cf80d89c1a712a01d5898fae7e3fb048049bb57d2"

PATCHES = [
    (
        '    a = p.parse_args()\n',
        '''    p.add_argument("--branch-from", type=Path, default=None)
    p.add_argument("--freeze-part", choices=("H", "C", "F"), default=None)
    p.add_argument("--branch-step", type=int, default=6000)
    a = p.parse_args()
    if (a.branch_from is None) != (a.freeze_part is None):
        raise ValueError("--branch-from and --freeze-part go together")
    if a.branch_from is not None and (
        a.backbone != "ae" or not a.cut_residual or not a.real or a.seed is None
        or a.shared_encoder or a.vicreg or a.recon_only or a.recon_weight
        or a.uniform or not a.code_batches or a.branch_step <= 0
        or a.branch_step % a.code_batches or a.steps <= a.branch_step
        or a.every <= 0 or a.branch_step % a.every or a.steps % a.every
        or a.branch_step % 50
    ):
        raise ValueError("branch needs the scan-only, separate-encoder real InfoNCE recipe and aligned checkpoints")
''',
    ),
    (
        '    args.content_channels = units  # the loss\'s slice; --content-units widens TailCode\'s head, not the backbone\'s\n',
        '''    first_step, branch_before, branch_meta = 0, None, None
    if a.branch_from is not None:
        import freeze282

        branch_before, branch_meta = freeze282.load_branch(model, pool, a)
        first_step = a.branch_step
    args.content_channels = units  # the loss's slice; --content-units widens TailCode's head, not the backbone's
''',
    ),
    (
        '    report = {"args": {k: str(v) for k, v in vars(a).items()}, "history": []}\n',
        '''    report = {"args": {k: str(v) for k, v in vars(a).items()}, "history": []}
    if branch_meta is not None:
        report["branch"] = branch_meta
''',
    ),
    (
        '        row = {"step": step, "loss": terms}\n',
        '''        row = {"step": step, "loss": terms}
        if branch_meta is not None:
            row["branch_audit"] = freeze282.audit(model, branch_before, a.freeze_part, step > first_step)
''',
    ),
    (
        '    record(0, {})\n',
        '    record(first_step, {})\n',
    ),
    (
        '    for step in range(1, a.steps + 1):\n',
        '    for step in range(first_step + 1, a.steps + 1):\n',
    ),
    (
        'f"{(time.time() - start) / step:.2f}s/step"',
        'f"{(time.time() - start) / (step - first_step):.2f}s/step"',
    ),
]


def render():
    data = SOURCE.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA:
        raise SystemExit("stage 267 trainer changed")
    text = data.decode()
    for old, new in PATCHES:
        if text.count(old) != 1:
            raise SystemExit(f"expected exactly one patch site: {old}")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    destination = HERE / "warm.py"
    text = render()
    if args.check:
        if text != destination.read_text():
            raise SystemExit("warm.py differs from generated copy")
    else:
        destination.write_text(text)
