"""Stand-in codes for a rehearsal of scorelong326.py: earlier stages' real codes of the same 1,000 people under the names of the 50,000-step
runs, at steps 20,000, 40,000 and 50,000 and at the untrained start. Known answers: the spot is lost by every whole-brain code (stage
302's W and Wr) and by the 128-unit codes (made without a spot); it is given back by the regional codes of "random" batches (stage 302's arm Rr
stands in g09; it holds the spot in 4 of seeds 6-10), but only from step 40,000 on: at 20,000 their g09 is the arm that lost it (Rn), so the
50,000-step reading has to count; "look-alike" regions never hold it. Sulcal width is at full strength in all of them, so it is not lost.

    python causal/stage326/mocklong326.py FOLDER [TAG]          (from the repository root) writes FOLDER/bundles, and
made-up reads of the single regions (their answers are in the code below) into FOLDER/run/reads.json"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mock326 as M  # noqa: E402
import scorelong326 as L  # noqa: E402

Q, C = L.Q, HERE.parent


def main(folder, tag="s326a20"):
    out = Path(folder) / "bundles"
    out.mkdir(parents=True)
    with np.load(C / "stage286" / "bundles" / f"{M.G128.format(166)}.npz", allow_pickle=True) as b:
        own = b["z_own"]
    floors = np.load(HERE / "sizing" / "untrained_a40.npz")

    def write(name, codes, steps):
        for step in steps:
            np.savez(out / f"{name}.{f's{step:05d}' if step else 'floor'}.npz", z_own=own, emb_view1=codes[0], emb_view2=codes[1],
                     meta=json.dumps({"source_run": f"runs/{name}", "step": step, "untrained": step == 0}))

    cube = lambda arm, s: M.views(C / "stage302" / "bundles" / f"{M.S302.format(arm, s)}.npz")
    lost, found = "_cube_codebatch_predict0_c8", "_cube_nb1999_codebatch_predict0_c8"
    for kind, arm in (("alike", "_codebatch_predict0_c11"), ("random", "_nb1999_codebatch_predict0_c11")):
        for s in Q.SEEDS["whole"]:
            write(L.run_name(tag, kind, 11, s), cube(arm, s), L.READ_AT)
        for s in L.FIVE:
            old = C / "stage286" / "bundles" / M.G128.format(160 + s)
            write(L.run_name(tag, kind, 128, s), M.views(f"{old}.npz"), L.READ_AT)
            write(L.run_name(tag, kind, 128, s), M.views(f"{old}.floor.npz"), [0])
            with np.load(C / "stage300" / "codes" / f"er_s{160 + s}.npz") as b:
                joined = b["code_test"]
            for k, n in enumerate(L.region_runs(tag, kind, s)):
                if k == 9:
                    write(n, cube(lost, s), [20000] if kind == "random" else L.READ_AT)
                    if kind == "random":
                        write(n, cube(found, s), [40000, 50000])
                else:
                    write(n, [joined[v][:, 8 * k : 8 * k + 8] for v in (0, 1)], L.READ_AT)
                write(n, floors[f"g{k:02d}_s{6 + s % 3}"], [0])
    planted = {}  # the single regions' reads, made up, so that the rehearsal reads only the joined codes and their table can be checked
    for step in L.R.LENGTHS:
        for kind in L.R.KINDS:
            for k, g in enumerate(Q.REGIONS):
                for s in L.FIVE:
                    r = [0.0] * 8
                    r[3] = 0.5 if (kind, g, step) == ("random", "g09", 50000) and s < 10 else 0.1  # the spot: g09 0/4 at 50,000, elsewhere 0/0
                    r[7] = 0.5 if s - 6 < k % 6 and kind == "alike" else 0.39  # sulcal width: region k holds it in k mod 6 of five
                    planted[f"{g} {kind} s{s} @{step}"] = [r, [x + 0.05 if x >= 0.4 else x for x in r]]
    (Path(folder) / "run").mkdir()
    (Path(folder) / "run" / "reads.json").write_text(json.dumps(planted))
    print(len(list(out.iterdir())), "stand-in codes in", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
