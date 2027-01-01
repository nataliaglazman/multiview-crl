"""Stage 420: stage 415's build of stage 301's trainer, with own-scan answers; writes warm.py.   python build420.py STAGE415/build415.py STAGE301/warm.py OUT"""
import hashlib
import importlib.util
import sys
from pathlib import Path

BUILT = "f08825ef319e"  # stage 415's warm.py


def build(build415, source):
    spec = importlib.util.spec_from_file_location("build415", build415)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    text = old.build(source)
    if hashlib.sha256(text.encode()).hexdigest()[:12] != BUILT:
        raise SystemExit("REFUSED: not stage 415's trainer")

    def swap(was, now):
        nonlocal text
        if text.count(was) != 1:
            raise SystemExit(f"REFUSED: {text.count(was)} places for {was!r}")
        text = text.replace(was, now)

    swap("    import local415  # stage 415\n    small = local415.prepare(model, units, a)\n",
         "    import local420  # stage 420\n    small = local420.prepare(model, units, a)\n    aug_small = np.random.default_rng(args.seed + 42000)  # stage 420: the second look's own moves\n")
    swap('    report["args"]["small_matches"] = str(local415.WEIGHT)  # stage 415: a resume must agree\n', '    report["args"]["small_matches"] = local420.settings()  # stage 420: a resume must agree\n')
    swap('local415.look(small, model, pool, {"validation": test, "training": train}, units, a.device)', 'local420.look(small, model, pool, {"validation": test, "training": train}, units, a.device, lambda y, g: jitter(y, a.jitter, a.rotate, g))')
    swap('        "predict_aug": predict_aug,\n    }\n', '        "predict_aug": predict_aug,\n        "aug_small": aug_small,\n    }\n')
    swap("            small.on = True  # stage 415: keep the 8 mm layer of this pass\n", '            small.on = local420.LOOK == "same"  # stage 420: keep the 8 mm layer of this pass\n')
    swap('        terms["small"] = small(pair)  # stage 415\n        loss = loss + local415.WEIGHT * terms["small"]\n',
         '        if local420.LOOK == "second":  # stage 420: the same scans, moved again\n            small.second((model.encoder, model.encoder_v1), jitter(clean, a.jitter, a.rotate, aug_small))\n'
         '        terms["small"] = small(pair)\n        loss = small.add(loss, terms["small"], code, step)\n')
    if "local415" in text:
        raise SystemExit("REFUSED: a line of stage 415 is left")
    return text


if __name__ == "__main__":
    Path(sys.argv[3]).write_text(build(sys.argv[1], Path(sys.argv[2]).read_bytes()))
