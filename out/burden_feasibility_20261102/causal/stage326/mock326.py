"""Stand-in codes for a rehearsal of score326.py: earlier stages' real codes of the same 1,000 people, under this stage's names.
Known answers: the spot is lost by every whole-brain code (stage 302's W and Wr) and by the 128-unit codes (made without a spot),
and given back by the "random" regional codes only (stage 302's arm Rr stands in g09; it holds the spot in 4 of seeds 6-10) and by
no "look-alike" one (arm Rn). Sulcal width is at full strength in all of them, so it is not lost and gets no verdict.

    python causal/stage326/mock326.py FOLDER          (from the repository root) writes FOLDER/bundles, and
made-up reads of the single regions (their answers are in the code below) into FOLDER/run/reads.json"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score326 as Q  # noqa: E402

C = HERE.parent
S302 = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a{}_20k_s{}"
G128 = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0_c128_20k_s{}"


def views(path):
    with np.load(path, allow_pickle=True) as b:
        return [b["emb_view1"], b["emb_view2"]]


def main(folder, tag="s326a40"):
    out = Path(folder) / "bundles"
    out.mkdir(parents=True)
    with np.load(C / "stage286" / "bundles" / f"{G128.format(166)}.npz", allow_pickle=True) as b:
        own = b["z_own"]
    floors = np.load(HERE / "sizing" / "untrained_a40.npz")

    def write(name, codes, untrained=False):
        np.savez(out / f"{name}{'.floor' if untrained else ''}.npz", z_own=own, emb_view1=codes[0], emb_view2=codes[1],
                 meta=json.dumps({"source_run": f"runs/{name}", "step": 0 if untrained else 20000, "untrained": untrained}))

    for kind, arm, cube in (("alike", "_codebatch_predict0_c11", "_cube_codebatch_predict0_c8"), ("random", "_nb1999_codebatch_predict0_c11", "_cube_nb1999_codebatch_predict0_c8")):
        for s in Q.SEEDS["whole"]:
            write(Q.run_name(tag, kind, 11, s), views(C / "stage302" / "bundles" / f"{S302.format(arm, s)}.npz"))
        for s in Q.SEEDS["wide"]:
            old = C / "stage286" / "bundles" / G128.format(160 + s)
            write(Q.run_name(tag, kind, 128, s), views(f"{old}.npz"))
            write(Q.run_name(tag, kind, 128, s), views(f"{old}.floor.npz"), True)
            with np.load(C / "stage300" / "codes" / f"er_s{160 + s}.npz") as b:
                joined = b["code_test"]
            for k, n in enumerate(Q.region_runs(tag, kind, s)):
                codes = views(C / "stage302" / "bundles" / f"{S302.format(cube, s)}.npz") if k == 9 else [joined[v][:, 8 * k : 8 * k + 8] for v in (0, 1)]
                write(n, codes)
                write(n, floors[f"g{k:02d}_s{6 + s % 3}"], True)
    planted = {}  # the single regions' reads, made up, so that the rehearsal reads only the joined codes and their table can be checked
    for kind in Q.R.KINDS:
        for k, g in enumerate(Q.REGIONS):
            for s in Q.SEEDS["regions"]:
                r = [0.0] * 8
                r[3] = 0.5 if (kind, g) == ("random", "g09") and s < 10 else 0.1  # the spot: g09 0/4, elsewhere 0/0
                r[7] = 0.5 if s - 6 < k % 6 and kind == "alike" else 0.39  # sulcal width: region k holds it in k mod 6 of five
                planted[f"{g} {kind} s{s}"] = [r, [x + 0.05 if x >= 0.4 else x for x in r]]
    (Path(folder) / "run").mkdir()
    (Path(folder) / "run" / "reads.json").write_text(json.dumps(planted))
    print(len(list(out.iterdir())), "stand-in codes in", out)


if __name__ == "__main__":
    main(sys.argv[1])
