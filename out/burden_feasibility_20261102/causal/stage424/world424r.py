"""Stage 424's rehearsal of the reading job on made-up people, in a copy of stage 384's rehearsal checkout (world384r.py's people). The right words are known in each world:
   wider     E and H chosen: T2 holds signals that T lacks, AE2 no more than AE.   YES; not YES; EDGE HOLDS; WIDER
   noedge    E and H chosen: T2 like T, AE2 as much as the contrastive ones.       not YES; YES; no edge; narrower
   nothing   D and C kept.                                                          both 'not chosen'; W exactly 0, the same
Stage 404's own reading program makes the saved numbers of T, S and AE on the same made-up codes, so gate G5 is tried against another program's output.
   python world424r.py make ADNI WORLD           in that checkout, with the job's PYTHONPATH
   python world424r.py driver SCRIPT ARGS        SCRIPT with the made-up table"""
import json
import runpy
import sys
from pathlib import Path

import both304 as B
import numpy as np
import world384r as Z


def make(adni, world):
    import read424 as R
    import score305 as S

    adni = Path(adni)
    o = adni / "stage424"
    (o / "curves").mkdir(parents=True, exist_ok=True)
    con, auto = ("D", "C") if world == "nothing" else ("E", "H")
    (o / "CHOICE_contrastive").write_text(con + "\n"), (o / "CHOICE_autoencoder").write_text(auto + "\n")
    R.setup(o)
    much, some, little = np.hstack([Z.Z, Z.E]), np.hstack([Z.Z, 0.35 * Z.E]), Z.Z[:, :20]
    holds = {"S": Z.Z, "T": some, "AE": little, "T2": much if world == "wider" else some, "AE2": little if world == "wider" else some}
    for k, path in R.Q.CODES.items():
        if k == "Rc0":
            continue
        s, r = holds[k[:-1]], np.random.default_rng([424, sum(map(ord, k)) + 1000 * int(k[-1]) + 7000 * (len(k) == 4)])  # each code its own noise, the same in every world
        x = np.stack([s @ r.standard_normal((s.shape[1], 512)) / s.shape[1] ** 0.5 + 1.5 * r.standard_normal((Z.N, 512)) for _ in range(2)])
        path = adni / path
        path.parent.mkdir(parents=True, exist_ok=True)
        S.save(path.parent, path.stem, {a: x[:, b] for a, b in Z.SPLIT.items()}, {a: Z.IDS[b] for a, b in Z.SPLIT.items()}, {"step": R.STEP[k[:-1]], "made": "up"})
    curve = lambda last: [{"step": k, "loss on new people": 1.0} for k in range(0, last + 1, 2000)]
    for arm, last in ((con, 20000), (auto, 40000)):
        for s in R.SEEDS if arm in "EFH" else ():
            (o / f"curves/final_{arm}_s{s}.json").write_text(json.dumps({"arm": arm, "seed": s, "round": "final", "start": {"made": "up"}, "training": {"made": "up"}, "curve": curve(last)}))
            (o / f"DONE_final_{arm}_s{s}").write_text("made up\n")
    (o / "DONE_choose").touch()
    (o / "choice.json").write_text(json.dumps({"people": [710, 180], "scans": {"made": "up"}, "score": dict.fromkeys("DEFABCH", 0.1), "saved scores again within": 0.0, "curves": {k: {"curve": curve(20000)} for k in "EFH"},
                                               "choice": {"contrastive": con, "autoencoder": auto}}))
    old = adni / "stage404"  # what stage 404's reading program needs
    (old / "curves").mkdir(parents=True, exist_ok=True)
    (old / "CHOICE").write_text("D\n")
    for s in R.SEEDS:
        (old / f"curves/final_s{s}.json").write_text(json.dumps({"arm": "D", "seed": s, "round": "final", "start": {}, "training": {}, "curve": curve(20000)}))
    (old / "choice.json").write_text(json.dumps({"choice": "D"}))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], sys.argv[3])
    else:
        B.table, sys.argv = Z.table, sys.argv[2:]
        runpy.run_path(sys.argv[0], run_name="__main__")
