"""Make tiny, checked changes in private copies of the two 1 mm trainers."""
import hashlib
from pathlib import Path
import sys


def one(src, old, new):
    if src.count(old) != 1:
        raise ValueError(old)
    return src.replace(old, new)


def build(root, dest, arm):
    dest.mkdir(parents=True, exist_ok=True)
    src = root / ("stage427" if arm == "auto" else "stage464") / "warm.py"
    if hashlib.sha256(src.read_bytes()).hexdigest()[:12] != ("c12a65a660a3" if arm == "auto" else "42366abc6007"):
        raise ValueError("unexpected parent trainer")
    code = src.read_text()
    code = one(code, "    for step in range(first + 1, a.steps + 1):",
               "    for step in range(first + 1, a.steps + 1):\n        small.step = step")
    if arm != "auto":
        code = one(code, 'local464.term(small, (model.encoder, model.encoder_v1), pair, clean)  # stage 464: the unmoved scans answer',
                   'local464.term(small, (model.encoder, model.encoder_v1), pair, clean)')
        if arm == "local":
            code = one(code, 'loss = loss + small.now * terms["small"]', 'loss = small.now * terms["small"]')
    (dest / "warm.py").write_text(code)
    code = (root / "stage464/whole464.py").read_text()
    code = code[code.index("def share("):code.index('if __name__ == "__main__":')]
    code = one(code, '"own scan, unmoved, weight 4.0"', '"independent second movement, contrast, 4.0"')
    code = one(code, 'for _ in range(int(batches)):', 'for batch in range(int(batches)):')
    code = one(code, 'seen = [net.net[: L.LAYER + 1](x) for net, x in zip((model.encoder, model.encoder_v1), clean.chunk(2))]',
               'seen = [maps(net, x, [470, step, batch, v]) for v, (net, x) in enumerate(zip((model.encoder, model.encoder_v1), clean.chunk(2)))]')
    if __import__("os").environ.get("TRIAL470") == "synthetic":
        code = one(code, 'logged[step]["global"], logged[step]["small"]', 'logged[max(50,step)]["global"], logged[max(50,step)]["small"]')
    header = 'import json\nfrom pathlib import Path\nfrom train470 import maps\n\n'
    (dest / "calibrate.py").write_text(header + code)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
