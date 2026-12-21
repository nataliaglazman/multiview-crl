#!/bin/bash
# From the research PC. The default check is entirely offline.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
tag=${1:?291, 292 or 292-r1}
case "$tag" in 291|292|292-r1) ;; *) exit 2 ;; esac
n=${tag%-r1}
mode=${2:-check}
case "$n:$mode" in 29[12]:check|29[12]:submit|29[12]:collect) ;; *) exit 2 ;; esac
D=out/burden_feasibility_20261102
common=$D/causal/stage291
S=$D/causal/stage$n
repo=/nfs/home/nglazman/crl-2/multiview-crl
root=$repo/$D
job=burden-s$tag
dest=$S
if [ "$tag" = 292-r1 ]; then dest=$S/r1; fi
host=aicheadnode
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export PYTHONPATH=$S:$common:$D/causal/stage281:$D/causal/stage287:$D/causal/stage260:$D/causal/stage251:$D/causal/stage187:$D/causal/stage208:$D:out/regional_pilot_20261028/shim:.:$D/causal/stage222
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$host" "$@"; }
if [ "$mode" = collect ]; then
    mkdir -p "$dest"
    test ! -e "$dest/score.json"
    remote "cd $root/adni/stage$tag && sha256sum -c DONE && python3 -" <<'PY'
import json, pathlib, re
text = pathlib.Path("score.json").read_text()
data = json.loads(text)
if re.search(r"[0-9]{3}_S_[0-9]{3,5}", text) or len(data["features"]) != 661 or not data["verdict"]:
    raise SystemExit("aggregate check failed")
PY
    remote "cd $root/adni/stage$tag && cat score.json" > "$dest/score.tmp"
    digest=$(remote "cd $root/adni/stage$tag && cut -d' ' -f1 DONE")
    test "$(sha256sum "$dest/score.tmp" | cut -d' ' -f1)" = "$digest"
    mv "$dest/score.tmp" "$dest/score.json"
    "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["verdict"],d.get("D",d.get("primary")))' "$dest/score.json"
    exit
fi

bash -n "$common/job.sh"
bash -n "$common/run.sh"
"$PY" -m unittest -q "test_score$n"
"$PY" "$S/score$n.py" --help >/dev/null
echo "stage $n checks passed. One CPU job $job using saved codes."
if [ "$mode" = check ] || [ "${DRY:-0}" = 1 ]; then exit 0; fi

remote "cd $root && test ! -e stage$tag && test ! -e adni/stage$tag && test ! -e adni/logs/stage$tag.log"
remote "cd $root/adni && bash -se" <<'CHECK'
for file in stage272/score.json stage281/score.json stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv \
 stage112b/{demographics,apoe}.csv stage115/{upenn_plasma,mmse}.csv stage146/tables stage173/tables \
 stage208/tables/ADNI_PICSLASHS_14Dec2026.csv bank_n4_96/{basis_t1,basis_flair}.npz bank_n4_96/{train,val,test}_{t1,flair,ids}.npy; do test -e "$file"; done
for seed in 42 1 2; do
    step=8
    if [ "$seed" = 1 ]; then step=16; fi
    test -s "stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s${seed}_step${step}k.npz"
    test -s "stage175/ae96_u512_s$seed/trained.npz"
done
CHECK
jobs=$(remote "runai training standard list --project nglazman --page-size 200 2>&1")
grep -qi 'Workload' <<< "$jobs" || { echo "Check Run:ai login"; exit 1; }
if grep -qw "$job" <<< "$jobs"; then echo "$job exists"; exit 1; fi
remote "cd $root && mkdir stage$tag && mkdir -p adni/logs"
files=("$common/job.sh" "$common/paired_inputs.py" "$S/score$n.py" "$S/NOTES.md")
scp -q -o BatchMode=yes "${files[@]}" "$host:$root/stage$tag/"
sha256sum "${files[@]}" | sed 's|  .*/|  |' | remote "cd $root/stage$tag && cat > files.sha256 && sha256sum -c files.sha256"
cmd="cd $repo && bash $D/stage$tag/job.sh $tag > $D/adni/logs/stage$tag.log 2>&1"
remote "runai training standard submit $job --project nglazman \
 --image aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm \
 --exclude-node h1 --exclude-node h2 --exclude-node h3 \
 --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G \
 --host-path path=/nfs,mount=/nfs,readwrite --command -- bash -c \"$cmd\""
