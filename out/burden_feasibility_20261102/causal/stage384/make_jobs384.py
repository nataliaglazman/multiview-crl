"""Writes stage 384's three job scripts: job_export384.sh (GPU), job_read384.sh and job_bias384.sh (CPU). Checked helper files and settings from stage 376's job; this stage's own steps."""
import hashlib
import re

src = open("../stage376/job376.sh").read().splitlines()
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
old = [x for x in src if re.match(r"check (\$|eval)", x) and not re.search(r"stage376/(refit376|rules|amendment)", x)]
flags = next(x for x in src if x.startswith("FLAGS="))
here = lambda *fs: [f"check $H/{f} {sha(f)}" for f in fs]
older = lambda *fs: [f"check $D/{f} {sha('../' + f)}" for f in fs]
CODES = """check $A/stage330/joined/F16_s42.npz 8e14e1679c13
check $A/stage330/joined/F16_s1.npz 728fb4f9e34c
check $A/stage330/joined/F16_s2.npz 7fa6fdb5dec1
check $A/stage352/joined/Ap_s42.npz ce88f95a1a57""".splitlines()
MORE = """check $A/stage375/joined/V_s0.npz 704bb37af7ff
check $A/stage330/joined/F64at512_s42.npz aa1cb5c536ef
check $A/stage330/joined/F64_s42.npz ff7903d53ffa""".splitlines()
HEAD = """#!/bin/bash
# Stage 384 (rules: causal/stage384/NOTES.md), {what} Nothing is trained; written by make_jobs384.py.
# Files with one row a person stay in adni/stage384 on the cluster. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended. A pod that is
# started again keeps the pieces that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage384 H=$D/stage384
stop() {{ echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }}
check() {{ # FILE SHA
    [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"
}}
clean() {{ # refuse an output that names a person
    local n; n=$(cat "$@" 2> /dev/null | grep -a -c -E '[0-9]{{3}}_S_[0-9]{{3,5}}' || true)
    [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
}}
{checks}
mkdir -p "$O/logs" || stop "no folder"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000  # keeps freed memory for the next piece; speed only
echo "$(date '+%F %T') START stage 384 {name} on $(hostname); rules sha256 $(sha256sum "$H/rules_frozen.md" | cut -c1-64)"
"""
MODULES = """python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {0}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
"""
GPU = """export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH=$H:$D/stage367:$D/stage330:$D/stage256:$D/stage252:$D/stage235:$D/stage225:$D/stage223:$D/stage221:$D/stage218:$D/stage214:$D/stage213:$D/stage212:$D/stage190:$D/stage179:$D/stage156:$D/stage90:$D:out/regional_pilot_20261028/shim:.
@M@nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch; assert torch.cuda.is_available()' || stop "no GPU"
python "$H/export384.py" --adni "$A" --nets384 "$H/networks" --nets252 "$D/stage252/networks" --out "$O" --limit 10200 > "$O/logs/export.log" 2>&1
tail -n 1 "$O/logs/export.log" | grep -q "^EXPORT COMPLETE" || stop "export: $(tail -n 1 "$O/logs/export.log" | cut -c1-250)"
clean "$O/report.json" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE export"
"""
CPU = """export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH=$H:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
@M@@FLAGS@
export FLAGS
saved() { for h in T1 FLAIR side; do for i in $(seq 0 17); do echo "$A/$1_${h}_$i.npz"; done; done; }
[ "$(cat $(saved stage371/parts/bias_F16) | sha256sum | cut -c1-12)" = "fa43eff79481" ] || stop "stage 371's saved parts of F16"
step() { # NAME COMMAND ARGS...
    local name=$1; shift
    python "$H/read384.py" "$@" > "$O/logs/$name.log" 2>&1 || stop "$name: $(grep -v '^ARM\\|^GRAM\\|^BIAS' "$O/logs/$name.log" | tail -n 1 | cut -c1-250)"
    echo "$(date '+%F %T') $name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-900)"
}
"""
READ = """[ "$(cat $(for h in T1 FLAIR side; do for i in $(seq 0 17); do echo "$A/stage371/parts/bias_Ap_${h}_$i.npz"; done; done) | sha256sum | cut -c1-12)" = "1571ba068b7f" ] || stop "stage 371's saved parts of Ap"
[ "$(cat $(saved stage376/parts/bias_FV) | sha256sum | cut -c1-12)" = "39f086204ab4" ] || stop "stage 376's saved parts of FV"
step prepare prepare "$O" --jobs 14 $FLAGS
step grams grams "$O" --adni "$A" --jobs 10
step gate_arms arms "$O" --set all --which gate --jobs 14
step gates gates "$O" --adni "$A"
step arms arms "$O" --set all --which rest --jobs 14
step scanner arms "$O" --set cov --which passed --jobs 14
step join join "$O"
mkdir -p "$O/fits"
for x in RS RV RR R L; do for r in 0 1 2; do echo "$x $r"; done; done > "$O/logs/fits.txt"
for x in AM AD S V M D; do echo "$x 0"; done >> "$O/logs/fits.txt"
again() { [ -s "$O/fits/$1_$2.npy" ] || python "$H/recount384.py" fit "$O" "$A" "$1" "$2" "$O/fits/$1_$2.npy"; }
export -f again
xargs -P 8 -L 1 bash -c 'again "$@"' _ < "$O/logs/fits.txt" > "$O/logs/fits.log" 2>&1 || stop "recount: $(tail -n 1 "$O/logs/fits.log" | cut -c1-200)"
python "$H/recount384.py" compare "$O" > "$O/logs/again.log" 2>&1
[ -s "$O/again.json" ] || stop "recount: $(tail -n 1 "$O/logs/again.log" | cut -c1-200)"
echo "$(date '+%F %T') $(tail -n 1 "$O/logs/again.log" | cut -c1-600)"
step rule rule "$O" --again "$O/again.json"
clean "$O"/*.json "$O/rule.txt" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE reading"
"""
BIAS = """[ -s "$O/result.json" ] || stop "the reading job has no result"
step bias bias "$O" --adni "$A" --jobs 14
step biasrule biasrule "$O" --adni "$A"
clean "$O"/*.json "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE bias"
"""
gpu_mods = {"export384": "stage384", "nets384": "stage384", "nets252": "stage252", "one367": "stage367", "window330": "stage330", "score252": "stage252", "score212": "stage212", "score190": "stage190"}
cpu_mods = {"read384": "stage384", "score376": "stage376", "all371": "stage371", "score375": "stage375", "plain317": "stage317", "fair344": "stage344", "one339": "stage339", "pairs328": "stage328", "ways323": "stage323",
            "score305": "stage305", "bias304": "quick", "both304": "quick", "core281": "stage281", "score281": "stage281", "code_to_code": "stage187", "swap_tests": "stage187", "panel_check": "stage90", "score260": "stage260"}
nets = [f"check $H/networks/{f} {sha('/data/natalia/public_nets_stage384/networks/' + f)}" for f in ("om_simclr.pt", "om_voco.pt", "om_mae.pt", "om_s3d.pt", "parity384.json")]
nets += ["check $D/stage252/networks/simclr.pt 52ced4b70639", "check $D/stage252/networks/resenc_twin.pt 18263f9840f5", "check $D/stage252/networks/parity252.json a0e7f81ab5fc"]
data = ["check $A/stage256/simclr_box_features.npz 3baf0cde7a0f", "check $A/stage212/parcels212.npz 9d7f0db99139", "check $A/bank_n4_192/bank_meta.json 77a269463387", "check $A/bank_n4_96/bank_meta.json f98a6dd4be09"]
gpu_checks = [*here("rules_frozen.md", "export384.py", "nets384.py"), *older("stage367/one367.py", "stage330/window330.py", "stage330/maps330.npz", "stage252/score252.py", "stage252/nets252.py", "stage212/score212.py", "stage190/score190.py"), *nets, *data, *CODES]
cpu_checks = [*old, *here("rules_frozen.md", "read384.py", "recount384.py"), *older("stage375/score375.py", "stage317/plain317.py", "stage330/maps330.npz"), data[1], *CODES, *MORE]
for name, what, body, checks, mods in (("export", "the GPU job: the layer before the codes, and public networks' features.", GPU, gpu_checks, gpu_mods), ("read", "the first CPU job: readings, gates, recount.", CPU + READ, cpu_checks, cpu_mods),
                                       ("bias", "the second CPU job: stage 376's bias test for what passed.", CPU + BIAS, cpu_checks, cpu_mods)):
    text = HEAD.format(what=what, name=name, checks="\n".join(checks)) + body.replace("@M@", MODULES.replace("{0}", repr(mods))).replace("@FLAGS@", flags)
    open(f"job_{name}384.sh", "w").write(text)
