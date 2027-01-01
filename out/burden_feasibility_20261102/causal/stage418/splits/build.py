from pathlib import Path
j=Path("../job418s2.sh").read_text()
L=j.splitlines()
head=[l for l in L if l.startswith("check ")]
i0=next(i for i,l in enumerate(L) if l.startswith("check ")); i1=max(i for i,l in enumerate(L) if l.startswith("check "))
pre="\n".join(L[:i1+1]); post="\n".join(L[i1+1:])
mods='''"$A"/stage418s2'''
def common(txt):
    txt = txt.replace('stage 418s2 changed', 'stage 418n2 changed')
    return txt.replace("stage418s2","stage418n2").replace("RULES_S.md","RULES_N2.md").replace("frozen_s2.sha256","frozen_n2.sha256").replace("side by side and the scanner","attempt M, new splits")
pre=common(pre); k=post.index("step() {"); mid=common(post[:k])
mid=mid.replace("{'aside418': 'stage418n2',","{'split418': 'stage418n2', 'aside418': 'stage418n2',")
step='''step() { # THREADS COMMAND ARGS...
    [ "$2" != result ] && [ -e "$O/logs/$2.done" ] && return
    OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 python "$H/split418.py" "$2" "$O" --adni "$A" "${@:3}" > "$O/logs/$2.log" 2>&1 || stop "$2: $(tail -n 1 "$O/logs/$2.log" | cut -c1-250)"
    touch "$O/logs/$2.done"
    echo "$(date '+%F %T') $2: $(tail -n 1 "$O/logs/$2.log" | cut -c1-200)"
}
'''
make=pre.replace("# Stage 418 (rules: RULES_N2.md), described only: local detail side by side, by kind of measure, the scanner and its cure. One processor job, no network trained.   bash out/burden_feasibility_20261102/stage418n2/job418s2.sh","# X")
def finish(txt,name,line2):
    a=txt.splitlines(); a[1]=line2; return "\n".join(a)+"\n"
Path("job_make418n2.sh").write_text(finish(pre+"\n"+mid+step+'step 12 make\nclean "$O"/logs/make.log\ngrep -a "^{" "$O/logs/make.log"\necho "$(date \'+%F %T\') JOB DONE"',"",'# Stage 418, attempt M (rules: RULES_N2.md): the two new splits of the people and their scans. One processor job.   bash out/burden_feasibility_20261102/stage418n2/job_make418n2.sh'))
Path("job_score418n2.sh").write_text(finish(pre+"\n"+mid+step+'step 12 sets\nstep 1 reads --jobs 16\nstep 1 bias --jobs 16\nstep 2 result\nclean "$O"/result.json "$O"/result.txt "$O"/logs/*.log\necho "$(date \'+%F %T\') JOB DONE"',"",'# Stage 418, attempt M (rules: RULES_N2.md): the answer. One processor job, nothing trained.   bash out/burden_feasibility_20261102/stage418n2/job_score418n2.sh'))
