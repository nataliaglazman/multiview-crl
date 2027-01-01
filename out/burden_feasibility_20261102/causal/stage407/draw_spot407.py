"""Stage 407, part 1b: check407.draw for the two later banks, whose second spot dataset() cannot pass (stage 302's and
stage 283's own configure() puts it on the renderer). check407.py is not changed. The twelve moves stay as they are; two are added:
  alone spot    the spot's own part (latent column 3, spread 1)
  fixed brain   brain moves and the spot keeps its value (differs from "alone brain" only in bank s302a, where value = .6 brain + .8 column 3)

    python causal/stage407/draw_spot407.py s302a|s283h OUT --people 150 --workers 5
"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "stage302"), str(HERE.parent / "stage283")]
import check407 as K

which = sys.argv[1]
BANK = D / f"bank_causal_nofield_fixedpos_{'s302a' if which == 's302a' else 's283h_s351'}"
spot = json.loads((BANK / ("bank302.json" if which == "s302a" else "bank283.json")).read_text())["spot"]
if which == "s302a":
    import spot302 as M
    assert (spot["link"], spot["own"], spot["own_part_column"], spot["parent_column"]) == (M.LINK, M.OWN, 3, 0)
    M.configure({"gain": spot["gain"], "radius": spot["radius"], "centre": spot["centre"], "no_room": "redraw"})
else:
    import spot as M
    assert spot["latent_column"] == 3 and tuple(spot["centre"]) == tuple(int(x) for x in M.CENTRE)
    M.configure({"gain": spot["gain"], "radius": spot["radius"], "no_room": "redraw"})
K.FACTORS["spot"] = 3
K.STEP["spot"] = 1.0
K.MOVES += [("alone", "spot"), ("fixed", "brain")]
plain = K.shift


def shift(z, kind, name, delta, *rule):
    if kind != "fixed":
        return plain(z, kind, name, delta, *rule)
    out = plain(z, "alone", name, delta, *rule)
    if which == "s302a":
        out[3] -= M.LINK / M.OWN * delta
    return out


K.shift = shift
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("which"); p.add_argument("out"); p.add_argument("--people", type=int, default=150); p.add_argument("--workers", type=int, default=5)
    a = p.parse_args(); a.bank = str(BANK); a.options = "{}"
    K.draw(a)
