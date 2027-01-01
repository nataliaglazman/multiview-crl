"""The answer on made-up readings of known size: right words, right lines, the second program agrees, a spoilt answer is caught.   python test_read422.py WORK"""
import json, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import read422 as M

W = Path(sys.argv[1]); W.mkdir()
def case(name, kinds, shift, want, spread=(.31, .32, .30)):
    O = W / name; (O / "parts").mkdir(parents=True); (O / "stage421").mkdir()
    (O / "files.json").write_text(json.dumps({"kinds": kinds})); (O / "gate.json").write_text('{"passes": true}')
    (O / "stage421/result.json").write_text(json.dumps({"arms": {"n_side": {"copies": spread}}}))
    rng = np.random.default_rng(1)
    base = rng.uniform(.6, .9, (1, 265)) + .02 * rng.standard_normal((1001, 1))
    for k in kinds:
        for w in M.WAYS:
            u = base - (shift[k] if w == "ll" else 0) + .003 * rng.standard_normal((1001, 1))
            np.savez(O / f"parts/{k}-{w}.npz", **{h: u for h in M.HOWS})
    M.result(SimpleNamespace(o=O, adni=O))
    r = json.loads((O / "result.json").read_text())
    got = [r["main"]["word"], *(r["single"][k]["word"] for k in kinds)]
    again = subprocess.run([sys.executable, "recount422.py", O / "draws.npz", O / "result.json"], capture_output=True, text=True)
    r["main"]["word"] = "RAISES" if got[0] != "RAISES" else "LOWERS"; (O / "spoilt.json").write_text(json.dumps(r))
    bad = subprocess.run([sys.executable, "recount422.py", O / "draws.npz", O / "spoilt.json"], capture_output=True, text=True)
    ok = got == want and again.returncode == 0 and bad.returncode != 0
    return f"{name}: {got} main line {r['main']['line']:.4f} lines {r['lines']} {'ok' if ok else 'WRONG ' + again.stdout + again.stderr}"
C = "CAN'T TELL"
said = [case("gain", ["u", "a", "n"], {"u": .04, "a": .03, "n": .04}, ["RAISES"] * 4), case("nothing", ["u", "a", "n"], {"u": .0, "a": .0, "n": .0}, [C] * 4),
        case("loss", ["u", "a"], {"u": -.04, "a": -.03}, ["LOWERS"] * 3), case("small", ["u", "a", "n"], {"u": .018, "a": .02, "n": .018}, ["RAISES", C, "RAISES", C]),
        case("wide", ["u", "a", "n"], {"u": .012, "a": .005, "n": .03}, [C, C, C, C], (.28, .33, .30))]
print("\n".join(said)); print("READ TEST", "FAILS" if any("WRONG" in x for x in said) else "PASSES")
