"""Make private trainer copies from the locked stage 418 sources."""
import hashlib
import sys
from pathlib import Path


def read(src, name, checksum):
    data = (src / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"unexpected parent {name}")
    return data.decode()


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


def build(src, out):
    out.mkdir(exist_ok=True, parents=True)
    warm = read(src, 'warm.py', 'f08825ef319efc16a67df52c768335dfbc17ca2c4bfbd09f5597cf3b3c71839e')
    runner = read(src, 'runl418.py', 'e448860d6b4c51053946b704b052c14198c3569bcd561e9ef32f95e6d0df9deb')
    warm = replace(warm, '    small = local415.prepare(model, units, a)',
                   '    from four435 import Fours\n    fours = Fours(a)\n    small = local415.prepare(model, units, a)')
    warm = replace(warm, '        loss = loss + local415.WEIGHT * terms["small"]',
                   '''        loss = loss + local415.WEIGHT * terms["small"]
        terms["four"], terms["correct4"], terms["spread4"] = fours(pair, indices, step)
        loss = loss + terms["four"]''')
    runner = replace(runner, 'f08825ef319e', hashlib.sha256(warm.encode()).hexdigest()[:12])
    runner = replace(runner, '("_predict0_c512_", None)', '("_predict0_aimlocal418_small256w0_c512_", "1.0")')
    runner = replace(runner, 'HALF_RIGHT, LOOK_AT = .5, 2500', 'HALF_RIGHT, LOOK_AT = 0., 2500')
    (out / 'warm.py').write_text(warm)
    (out / 'runl435.py').write_text(runner)


if __name__ == '__main__':
    build(*map(Path, sys.argv[1:]))
