"""Makes stage 416's trainer copy (trainer/warm.py) from stage 392's (980164f79e62): --init-run is allowed with --backbone ae and starts such a run from the saved network. Every change is an exact
replacement that must match once. Rules in causal/stage416/RULES.md.   python make_warm416.py
"""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE, SOURCE_SHA = HERE.parent / "stage392" / "trainer" / "warm.py", "980164f79e62"
REFUSED = '''        or a.head_dropout or a.init != "cold" or a.init_run is not None or a.frozen_backbone
    ):
        raise ValueError(
            "--backbone ae needs'''
CUT = '''            cut_residual_channel(model)
            print("input: the scan alone; E512's untrained weights with the residual channel's removed", flush=True)
'''
EDITS = [
    (REFUSED, REFUSED.replace(" or a.init_run is not None", "")),
    (CUT, CUT + '''        if a.init_run is not None:  # stage 416: this arm's saved network and code map, as the other branch does below
            start = torch.load(a.init_run, map_location="cpu")
            model.load_state_dict(start["model"])
            pool.load_state_dict(start["pool"])
            print("started from", a.init_run, "saved at step", start["step"], "(stage 416)", flush=True)
'''),
]


def main():
    text = SOURCE.read_text()
    if hashlib.sha256(text.encode()).hexdigest()[:12] != SOURCE_SHA:
        raise SystemExit(f"{SOURCE} is not {SOURCE_SHA}")
    for k, (old, new) in enumerate(EDITS, 1):
        if text.count(old) != 1 or old == new:
            raise SystemExit(f"edit {k} matches {text.count(old)} times")
        text = text.replace(old, new)
    (HERE / "trainer").mkdir(exist_ok=True)
    (HERE / "trainer/warm.py").write_text(text)
    print("wrote trainer/warm.py", hashlib.sha256(text.encode()).hexdigest()[:12], len(EDITS), "edits")


if __name__ == "__main__":
    main()
