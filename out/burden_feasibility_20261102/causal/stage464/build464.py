"""Stage 464: stage 421's trainer with small matches answered by the scan's own unmoved picture; writes warm.py.   python build464.py STAGE421/warm.py OUT"""
import hashlib
import sys
from pathlib import Path

SOURCE = "24518f19c93e"


def build(source):
    if hashlib.sha256(source).hexdigest()[:12] != SOURCE:
        raise SystemExit("REFUSED: not stage 421's trainer")
    text = source.decode()

    def swap(was, now, times=1):
        nonlocal text
        if text.count(was) != times:
            raise SystemExit(f"REFUSED: {text.count(was)} places for {was!r}")
        text = text.replace(was, now)

    swap("    import local421  # stage 421\n    small = local421.prepare(model, units, a)\n", "    import local464  # stage 464\n    small = local464.prepare(model, units, a)\n")
    swap('report["args"]["small_matches"] = str(local421.WEIGHT)  # stage 421', 'report["args"]["small_matches"] = local464.settings()  # stage 464')
    swap('local421.look(small, model, pool, {"validation": test, "training": train}, units, a.device)', 'local464.look(small, model, pool, {"validation": test, "training": train}, units, a.device, lambda y, g: jitter(y, a.jitter, a.rotate, g))')
    swap("            small.on = True  # stage 421: keep the 8 mm layer of this pass\n", "")
    swap("            small.on = False\n", "")
    swap('        terms["small"] = small(pair)  # stage 421\n        loss = loss + local421.WEIGHT * terms["small"]\n',
         '        terms["small"] = local464.term(small, (model.encoder, model.encoder_v1), pair, clean)  # stage 464: the unmoved scans answer\n        loss = loss + small.now * terms["small"]\n')
    swap("str(local421.WEIGHT)", "local464.settings()", 3)
    swap("local421.SAVE", "local464.SAVE")
    if "local421" in text:
        raise SystemExit("REFUSED: a line of stage 421 is left")
    return text


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(build(Path(sys.argv[1]).read_bytes()))
