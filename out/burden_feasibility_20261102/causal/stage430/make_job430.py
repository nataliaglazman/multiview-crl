"""Writes stage 430's training job from stage 428's: its checks, clock, restarts and export. New: the setting of the small matches instead of the size of the code."""
import hashlib

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
t = open("../stage428/job_train428.sh").read()


def swap(a, b, n=1):
    global t
    assert t.count(a) == n, (t.count(a), a)
    t = t.replace(a, b)


i = t.index("set -uo pipefail")
t = """#!/bin/bash
# Stage 430 (rules: causal/stage430/NOTES.md) inside one Run:ai V100: stage 415's network (2 mm, 512 numbers a scan) with other small matches.
#   bash out/burden_feasibility_20261102/stage430/job_train430.sh SETTING SEED      SETTING: 64, 1024, avg or cell
# Gate P (once for each seed: this stage's program with stage 415's own 256 boxes gives the first 500 steps of its saved run), the run (saved every 1,000 steps: a pod that starts again goes on from
# there), gate T, its codes at step 20,000. At most 75 minutes of a graphics card over all its starts (cell: 110). Written by make_job430.py.
# Always exits 0 (Run:ai would start the pod again); the last line says how it ended. S430_* shorten a test on made-up scans; no job sets them.
""" + t[i:]
swap("KIND=${1:?KIND} UNITS=${2:?UNITS} SEED=${3:?SEED}", "SET=${1:?SETTING} SEED=${2:?SEED}")
a, b = t.index('case "$UNITS" in'), t.index("export S415_BOXES")
t = t[:a] + '''case "$SET" in 64|1024|avg) LIMIT=${S430_LIMIT:-4500} ;; cell) LIMIT=${S430_LIMIT:-6600} ;; *) stop "unsupported setting $SET" ;; esac
me=${SET}_s$SEED
''' + t[b:]
swap(" LIMIT=${S428_LIMIT:-4500}\n", "\n")
swap("export S415_BOXES=$A/stage212/parcels212.npz", "export S430_BOXES=${S430_BOXFILE:-$H/boxes430.npz}")
a, b = t.index("for pair in "), t.index("; do\n    [ \"$(sha256sum")
files = ["stage430/NOTES.md", "stage430/local430.py", "stage430/whole430.py", "stage428/check428.py", *(f"stage415/{x}" for x in ("local415.py", "warm.py", "whole415.py")), "stage333/whole333.py", "stage305/region305.py",
         *(f"stage301/{x}" for x in ("run_resumable.sh", "resume301.py")), "stage228/warm.py", "stage228/export228.py"]
t = t[:a] + "for pair in " + " ".join(f"{f}:{sha('../' + f)[:12]}" for f in files) + " stage90/adni_width.py:04369a9e05ec" + t[b:]
swap('"$S415_BOXES"', '"$S430_BOXES"')
swap('${S428_BOXES_SHA:-9d7f0db99139}" ] || stop "other boxes than stage 212\'s"', '${S428_BOXES_SHA:-' + sha("boxes430.npz")[:12] + '}" ] || stop "other boxes than the checked ones"')
swap("TRAIN_PATH=$D/$FIRST:", "TRAIN_PATH=$H:$D/stage415:")
swap("H=$D/stage428 O=$A/stage428", "H=$D/stage430 O=$A/stage430"), swap("START stage 428,", "START stage 430,")
a, b = t.index("RUN=adni_n4_96_"), t.index("FLAGS=(")
t = t[:a] + '''RUN=adni_n4_96_codebatch_predict0_small${SET}w4_c512_20k_j1p5_aeenc_scanonly_s$SEED
S=${RUN/_small${SET}w4_/_small256w4_}      # stage 415's run of this seed
''' + t[b:]
swap("old=$O/repeat/${S/_c512_20k_/_c512_500_}_for_c$UNITS oldlog=$O/logs/repeat_$me.log gate=$O/repeat_${KIND}_s$SEED.json", "old=$O/repeat/${S/_c512_20k_/_c512_500_}_for_$SET oldlog=$O/logs/repeat_$me.log gate=$O/repeat_s$SEED.json")
swap('python "$D/${WAY[0]}" "${WAY[@]:1}" "$BANK" "$old"', 'python "$H/whole430.py" train 256 "$BANK" "$old"')
swap('python "$D/${WAY[0]}" "${WAY[@]:1}" "$BANK" "$A/runs/$RUN"', 'python "$H/whole430.py" train "$SET" "$BANK" "$A/runs/$RUN"')
swap("${WAY[*]}, $FIRST/warm.py", "whole430.py train $SET, stage415/warm.py")
swap("--content-units $UNITS", "--content-units 512"), swap('--content-units "$UNITS"', "--content-units 512")
swap("$H/check428.py", "$D/stage428/check428.py", 2)
a, b = t.index("for line in '^whole scans"), t.index("said=$(python \"$D/stage428/check428.py\" check")
t = t[:a] + '''for line in '^whole scans, .* shifts of up to 1.5 voxels' '^input: the scan alone' 'code units 512$' '^small matches: .* weight 4.0' "^stage 430 setting $SET: "; do
    grep -qa "$line" "$A/logs/$RUN.log" || stop "$me: its log lacks: $line"
done
''' + t[b:]
swap('"$KIND" "$UNITS" "$SEED"', 'small 512 "$SEED"')
swap('.npz" "$step" "$UNITS"', '.npz" "$step" 512', 2)
t = t.replace("S428_", "S430_")
assert not any(x in t for x in ("UNITS", "KIND", "WAY", "FIRST", "MID", "S415_")) or t.count("UNITS") == 1, [x for x in t.splitlines() if any(y in x for y in ("UNITS", "KIND", "WAY", "FIRST", "MID", "S415_"))]
open("job_train430.sh", "w").write(t)
