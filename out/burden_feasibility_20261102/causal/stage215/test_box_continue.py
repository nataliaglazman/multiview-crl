"""Stage 215's continuation on stand-ins (stage 213's toy bank; the PC's GPU when present).

1. The draws continue exactly: stage 213's trainer run to 2N steps and a run to N continued to 2N see the same boxes,
   subjects and shifts at every step after N (step_backward is wrapped to record them).
2. The continued run starts from the source's network, writes the rules' files, and box_infonce.py's export reads it.

    python test_box_continue.py OUT_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage213")]
import box_continue as C  # noqa: E402
import box_infonce as B  # noqa: E402
import test_box_infonce as TB  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def recorded(fn):
    seen = []
    original = B.step_backward

    def wrapper(model, t1, fl, labels, centres, boxes, subjects, s1, s2, *rest):
        seen.append((boxes.cpu().numpy().copy(), subjects.cpu().numpy().copy(), s1.cpu().numpy().copy(),
                     s2.cpu().numpy().copy()))
        return original(model, t1, fl, labels, centres, boxes, subjects, s1, s2, *rest)

    B.step_backward = wrapper
    try:
        fn()
    finally:
        B.step_backward = original
    return seen


def test_continue(out):
    bank, parcels, _ = TB.toy_bank(out)
    common = ["--seed", "7", "--key", "TOY", "--boxes", "4", "--subjects", "32", "--units", "8", "--jitter", "1",
              "--every", "50", "--window", "14", "--device", DEVICE]
    whole = recorded(lambda: B.main(["train", str(bank), str(parcels), str(out / "whole"), "--steps", "120"] + common))
    B.main(["train", str(bank), str(parcels), str(out / "half"), "--steps", "60"] + common)
    later = recorded(lambda: C.main([str(out / "half"), str(out / "cont"), "--steps", "120", "--every", "50",
                                     "--device", DEVICE]))
    assert len(whole) == 120 and len(later) == 60
    for a, b in zip(whole[60:], later):
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
    start = torch.load(out / "cont" / "model_start.pt", map_location="cpu")
    source = torch.load(out / "half" / "model.pt", map_location="cpu")
    assert all(torch.equal(start[key], source[key]) for key in source)
    cfg = json.loads((out / "cont" / "config.json").read_text())
    assert cfg["stage"] == 215 and cfg["start_step"] == 60 and cfg["steps"] == 120 and (out / "cont" / "DONE").exists()
    recs = [json.loads(line) for line in (out / "cont" / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in recs] == [100, 120]
    B.main(["export", str(out / "cont"), str(out / "cont.npz"), "--device", DEVICE])
    e = np.load(out / "cont.npz")
    assert e["test_t1"].shape == (64, 4, 8) and np.isfinite(e["test_t1"]).all()
    print("continue: steps 61-120 see the same boxes, subjects and shifts as an unbroken 120-step run; the run starts "
          "from the source's network; records continue the step count; the export reads it")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    test_continue(out)
    print("TEST BOX_CONTINUE PASSES")
