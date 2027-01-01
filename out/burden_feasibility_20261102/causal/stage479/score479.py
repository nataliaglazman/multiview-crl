"""Stage 479: stage 463's scorer (score463.py, unchanged) with this stage's list of networks. One difference: stage 460 saved the bias of one of the three known networks only (o), so the bias of the two others is counted here too.
  python score479.py read|result|bias|biasresult O --adni A [--jobs J]"""
import json

import netlist as N
import score463 as M

ALL = [f"{k}{s}" for k in M.ORDER for s in N.COPIES[k]]
THERE = [f"o{s}" for s in N.THREE]   # their bias is in stage460/bias


def biased(O):
    left_out = json.loads((O / "way.json").read_text())["way"] == "left out"
    return [x for x in ALL if not left_out or x not in THERE], ALL


def bias_result(O, A, first=M.bias_result):
    M.KNOWN, keep = THERE, M.KNOWN
    try:
        return first(O, A)
    finally:
        M.KNOWN = keep


M.biased, M.bias_result = biased, bias_result
if __name__ == "__main__":
    M.main()
