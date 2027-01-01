"""Writes stage 406's three job scripts from stage 384's: its checks of helper files, its flags; this stage's own steps."""
import hashlib
import re

sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
S = "../stage384/"
gpu, cpu = open(S + "job_export384.sh").read(), open(S + "job_read384.sh").read()
here = lambda *fs: "".join(f"check $H/{f} {sha(f)}\n" for f in fs)
older = lambda *fs: "".join(f"check $D/{f} {sha('../' + f)}\n" for f in fs)
checks = lambda text: [x for x in text.splitlines() if x.startswith("check $") or x.startswith("check eval")]
head = lambda text: text[: text.index("check $", text.index("clean()"))]


def fresh(text, title):
    h = re.sub(r"# Stage 384 .*", f"# Stage 406 (rules: causal/stage406/rules_frozen.md), {title} Nothing is trained; written by make_jobs406.py.", head(text), count=1).replace("adni/stage384", "adni/stage406").replace("H=$D/stage384", "H=$D/stage406")
    tail = text[text.index('mkdir -p "$O/logs"'):text.index("export OMP_NUM")]
    return h, tail.replace("stage 384", "stage 406")


NAMES = {"aeenc": ((42, "stage290", "16k", "8692c5af8675"), (1, "stage290", "10k", "2a2a2f66e123"), (2, "stage290", "12k", "3a5f6d91ff55"), (3, "stage338", "16000", "34791dc633f3"), (4, "stage338", "12000", "f486cf66ec7a"), (5, "stage338", "16000", "f4927640d339"),
                   (42, "stage276", "20k", "e8bf61fdcb94"), (1, "stage276", "20k", "6f381b40e77e"), (2, "stage276", "20k", "b732de19d0fd")),
         "aerecon": ((42, "stage313", "16000", "c4cc77fb4f26"), (1, "stage313", "10000", "5c6fc88bea08"), (2, "stage313", "12000", "114819a51d38"), (3, "stage338", "16000", "9dca23a00d15"), (4, "stage338", "12000", "8259e44bc11a"), (5, "stage338", "16000", "c73e7cc31f89"),
                     (42, "stage344", "20000", "5cc6881228cb"), (1, "stage344", "20000", "87b7ac442339"), (2, "stage344", "20000", "a7bf4a680348"))}
codes = "".join(f"check $A/{d}/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_{loss}5_scanonly_s{s}_step{k}.npz {x}\n" for loss, v in NAMES.items() for s, d, k, x in v)
h, t = fresh(gpu, "the GPU job: the codes and inner layers of thirty whole-brain networks.")
keep = [x for x in checks(gpu) if re.search(r"one367|window330|maps330|parcels212|n4_192", x)]
path = re.search(r"^export PYTHONPATH=.*", gpu, re.M).group().replace("$H:", "$H:$D/stage400:$D/stage384:$D/stage313:")
open("job_export406.sh", "w").write(h + here("rules_frozen.md", "export406.py") + older("stage400/export400.py", "stage384/export384.py", "stage313/warm.py") + "check $A/stage384/ids.npy 4536ed32a42e\n" + "\n".join(keep) + "\n" + codes + t + "export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4\n" + path + """
python - <<'END' || stop "a module comes from another place"
import importlib

for m, d in {"export406": "stage406", "export400": "stage400", "export384": "stage384", "warm": "stage313", "window330": "stage330"}.items():
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch; assert torch.cuda.is_available()' || stop "no GPU"
python "$H/export406.py" --adni "$A" --out "$O" --limit 2700 > "$O/logs/export.log" 2>&1
tail -n 1 "$O/logs/export.log" | grep -q "^EXPORT COMPLETE" || stop "export: $(tail -n 1 "$O/logs/export.log" | cut -c1-250)"
clean "$O/report.json" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE export"
""")
keep = [x for x in checks(cpu) if not x.startswith("check $H/")]
body = cpu[cpu.index("export OMP_NUM"):cpu.index("saved()")].replace("PYTHONPATH=$H:", "PYTHONPATH=$H:$D/stage400:$D/stage384:").replace("{'read384'", "{'read406': 'stage406', 'read400': 'stage400', 'read384'")
STEPS = """for x in "R1 9053157568bf" "R1e 39eb811e997a" "P1e 96444c5dfadc"; do
    set -- $x
    [ "$(cat $(for i in $(seq 0 17); do echo "$A/stage371/parts/bias_$1_side_$i.npz"; done) | sha256sum | cut -c1-12)" = "$2" ] || stop "stage 371's saved parts of $1"
done
step() { # COMMAND ARGS...
    python "$H/read406.py" "$1" "$O" --adni "$A" "${@:2}" > "$O/logs/$1.log" 2>&1 || stop "$1: $(grep -v '^ARM\\|^BIAS' "$O/logs/$1.log" | tail -n 1 | cut -c1-250)"
    echo "$(date '+%F %T') $1: $(tail -n 1 "$O/logs/$1.log" | cut -c1-300)"
}
"""
for name, title, does in (("read", "the first CPU job: readings.", """tail -n 1 "$O/logs/export.log" | grep -q "^EXPORT COMPLETE" || stop "the GPU job's files are not complete"
step arms --jobs 14
step result
clean "$O"/{report,result,gate}.json "$O/rule.txt" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE reading"
"""), ("bias", "the second CPU job, only if question 1 holds: the bias test.", """tail -n 1 "$O/logs/result.log" | grep -qx "RESULT HOLDS" || stop "question 1 does not hold"
step bias --jobs 14
step biasresult
clean "$O"/{result,bias}.json "$O/bias.txt" "$O"/logs/*.log
echo "$(date '+%F %T') JOB DONE bias"
""")):
    h, t = fresh(cpu, title)
    open(f"job_{name}406.sh", "w").write(h + here("rules_frozen.md", "read406.py") + older("stage400/read400.py", "stage384/read384.py") + "\n".join(keep) + """
check $A/stage384/ids.npy 4536ed32a42e
check $A/stage384/local/people.npz ed14c1d7d228
check $A/stage400/local/people.npz bebf1406eace
""" + t.replace("stage 406 read", f"stage 406 {name}") + body + STEPS + does)
