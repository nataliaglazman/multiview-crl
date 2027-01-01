"""Writes stage 427's training job from stage 421's: its checks, clock, restarts, gates and export; what is new is gate S (the share), the settings and the partner."""
import hashlib

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
t = open("../stage421/job_train421.sh").read()


def swap(a, b, n=1):
    global t
    assert t.count(a) == n, (t.count(a), a)
    t = t.replace(a, b)


i = t.index("set -uo pipefail")
t = """#!/bin/bash
# Stage 427 (rules: causal/stage427/NOTES.md) inside one Run:ai V100 of 32 GB: one seed. Stage 313's 1 mm autoencoder with 256 small matches answered by the scan's own unmoved picture.
#   bash out/burden_feasibility_20261102/stage427/job_train427.sh SEED
# Gate S (how strong the small matches pulled in stage 421's network of this seed); gate P (weight 0, the small matches computed all the same, gives the plain autoencoder's own first 500 steps); gate M
# (its memory, and its seconds a step: more than 3.0, or no room in the time left, and nothing is trained); the run (saved every 1,000 steps: a pod that starts again goes on from there); gate T; its
# codes at step 20,000. At most 61,200 s (17 hours) of a graphics card over all its starts. Written by make_job427.py.
# Always exits 0 (Run:ai would start the pod again); the last line says how it ended. The other S427_* shorten a test on made-up scans; no job sets them.
""" + t[i:]
j, k = t.index("TAG=${S421_TAG"), t.index("A=${S421_ADNI")
t = t[:j] + t[k:]
j, k = t.index('[[ "$TAG" =~'), t.index('case "$SEED" in')
t = t[:j] + t[k:]
swap("bank_n4_192$TAG", "bank_n4_192"), swap("stage421$TAG", "stage421"), swap("n4_192${TAG}", "n4_192", 2)
swap("usage: job_train421.sh", "usage: job_train427.sh"), swap("LIMIT:-28000", "LIMIT:-61200")
swap("S421_BOXES=${S421_BOXFILE:-$H/boxes421.npz}", "S421_BOXES=${S427_BOXFILE:-$D/stage421/boxes421.npz}")
a, b = t.index("for pair in "), t.index("; do\n    [ \"$(sha256sum")
files = ["stage427/NOTES.md", "stage427/local427.py", "stage427/warm.py", "stage427/whole427.py", "stage421/local421.py", "stage415/local415.py", "stage276/warm.py", "stage276/export276.py"]
t = t[:a] + "for pair in " + " ".join(f"{f}:{sha('../' + f)}" for f in files) + " stage90/adni_width.py:04369a9e05ec" + t[b:]
swap("_c512_20k_j3_aeenc5_scanonly_s$SEED      # stage 276's run (with a tag: the same run on the other scans, needed first; gates P and T read its log and report)", "_c512_20k_j3_aerecon5_scanonly_s$SEED      # the plain autoencoder (stages 313 and 344); gates P and T read its log and report")
swap("RUN=adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s$SEED", "C=adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s$SEED      # stage 421's, gate S\nRUN=adni_n4_192_codebatch_predict0_own256share_c512_20k_j3_aerecon5_scanonly_s$SEED")
swap('--resume --fifth-conv --seed "$SEED")', '--resume --fifth-conv --seed "$SEED" --recon-only --one-scan-type-at-a-time)')
swap("old=$O/repeat/${RUN/_small256w4_c512_20k_/_small256w0_c512_500_}", """passed() { [ -e "$1" ] && grep -q '"passes": true' "$1"; }
if ! passed "$O/share_s$SEED.json"; then
    PYTHONPATH=$H:$D/stage421:$D/stage415:$D/stage90:$D:$SHIM timeout "$(left)" python "$H/whole427.py" share "$A/runs/$C" "$O/share_s$SEED.json" > "$O/logs/share_s$SEED.log" 2>&1 || stop "seed $SEED: gate S: $(tail -n 1 "$O/logs/share_s$SEED.log" | cut -c1-200)"
fi
passed "$O/share_s$SEED.json" || stop "seed $SEED: gate S"
part=$(python -c "import json, sys; print(format(json.load(open(sys.argv[1]))['share'], '.6g'))" "$O/share_s$SEED.json") || stop "seed $SEED: no share"
SETTINGS="own scan, unmoved, share $part"
echo "$(date '+%F %T') gate S passes: the small matches' gradient at the code is held at $part times the main loss's"

old=$O/repeat/${RUN/_own256share_c512_20k_/_own256w0_c512_500_}""")
swap('whole421.py" train 0 ', 'whole427.py" train w0 ')
swap('''    python -c "import sys; sys.exit(float('$pace') * $STEPS + 900 > $(left))"''', '''    python -c "import sys; sys.exit(float('$pace') > ${S427_SLOWEST:-3.0})" || stop "seed $SEED: gate M: $pace s a step is more than 3.0; nothing trained"
    python -c "import sys; sys.exit(float('$pace') * $STEPS + 900 > $(left))"''')
swap("whole421.py train 4, stage421/warm.py", "whole427.py train share=$part, stage427/warm.py")
swap('whole421.py" train 4 ', 'whole427.py" train "share=$part" ')
swap(".* weight 4.0'", ".* own scan, unmoved, share '")
swap('"$STEPS" "$EVERY" "$O/curves', '"$STEPS" "$EVERY" "$SETTINGS" "$O/curves')
swap('"$O/repeat_s$SEED.json" | grep -a', '"$O/repeat_s$SEED.json" "$O/share_s$SEED.json" | grep -a')
keep = {"stage421/boxes421.npz": "@1@", "S421_BOXES=": "@2@", "$S421_BOXES": "@3@", "$D/stage421:": "@4@", "stage421/local421.py": "@5@", "stage 421's": "@6@"}
for x, y in keep.items():
    t = t.replace(x, y)
t = t.replace("stage 421", "stage 427").replace("stage421", "stage427").replace("whole421", "whole427").replace("S421_", "S427_")
for x, y in keep.items():
    t = t.replace(y, x)
open("job_train427.sh", "w").write(t)
