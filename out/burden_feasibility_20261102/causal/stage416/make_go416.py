"""Writes go416.sh from stage 404's go404.sh by exact, counted replacements.   python make_go416.py"""
import hashlib
from pathlib import Path

t = Path("../stage404/go404.sh").read_text()
assert hashlib.sha256(t.encode()).hexdigest()[:12] == "1a9d6049e8b1"


def change(old, new, times=1):
    global t
    assert t.count(old) == times, (old, t.count(old))
    t = t.replace(old, new)


change(t[: t.index("set -uo pipefail")], """#!/bin/bash
# Stage 416 (rules: RULES.md, frozen): sends the jobs that Natalia approved on 28 Dec 2026, 19:15 GMT ("Pilot: 4 parcels, plain and i-Mix"), each once.
#   DRY=1 bash go416.sh     every check, nothing copied or sent
#   bash go416.sh           goes on in the background (log: wait.log): one job with the four plain runs, four jobs with one i-Mix run each; when all have ended, the reading job if at least one arm is whole
# Written by make_go416.py from stage 404's go404.sh. It never sends a name that is in submitted.txt. Run again after a stop, it goes on with what was not sent yet. Group results come back to back/. At most five GPU jobs.
""")
change("grep -q \"^CHECK COPY 404 PASSES\" check_copy404.txt", 'grep -q "^G1 PASSES" trainer.log && grep -q "^trainer copy $(sha256sum trainer/warm.py | cut -c1-12)," trainer.log')
change("RULES.md warm.py whole404.py tune404.py read404.py job_train404.sh job_cpu404.sh job_read404.sh", "RULES.md trainer/warm.py region416.py curve416.py read416.py job_train416.sh job_read416.sh")
change("S_RUN=adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly\n", "REGIONS='g03 g05 g09 g10'\n")
change("""[ "$(grep -cE -- '-(tune|final)-' submitted.txt)" -lt 7 ] || [[ $name != *-tune-* && $name != *-final-* ]] || halt "the seven GPU runs are used up\"""",
       """[ "$(grep -cE -- '-(l|x-g..)$' submitted.txt)" -lt 5 ] || [[ $name = *-read ]] || halt "the five GPU jobs are used up\"""")
a, b = t.index("    for j in job_train404.sh job_cpu404.sh; do"), t.index("    bad=$(grep '^check '")
t = t[:a] + """    for pair in $(grep -oE 'stage[0-9a-z/_]+\\.[a-z]+:[0-9a-f]{12}' job_train416.sh | grep -v '^stage416/'); do
        [ "$(remote "sha256sum $R/${pair%%:*} 2> /dev/null" | cut -c1-12)" = "${pair##*:}" ] || halt "the cluster's ${pair%%:*} is not ${pair##*:}"
    done
""" + t[b:]
a, b = t.index('    need="stage353/'), t.index("    free=$(remote")
t = t[:a] + """    need="stage330/DONE_cut bank_n4_192/train_t1.npy bank_n4_96/train_t1.npy stage384/local/people.npz stage384/parts/all_Rc_0_T1.npy stage384/parts/all_Rc_0_FLAIR.npy stage384/parts/all_Rc_0_side.npy"
    for g in $REGIONS; do
        run=adni_n4_192_F16_${g}_codebatch_predict0_c32_20k_j3_aeenc_scanonly
        need="$need runs/${run}_s42/report.json"; for s in 42 1 2; do need="$need stage330/exports/${run}_s${s}_step20000.npz"; done
        h=$(grep -oE "\\[$g\\]=[0-9a-f]{12}" job_train416.sh | cut -d= -f2)
        [ "$(remote "sha256sum $R/adni/runs/${run}_s42/model_20000.pt 2> /dev/null" | cut -c1-12)" = "$h" ] || halt "the saved network of $g is not $h"
    done
    bad=$(remote "cd $R/adni && for f in $need; do test -s \\$f || echo \\$f; done; echo checked") || halt "the cluster does not answer"
    [ "$bad" = checked ] || halt "missing on the cluster: $(echo $bad | cut -c1-300)"
    say "on the cluster: every named file is the checked one, the four saved networks and the twelve codes of step 20,000 are there"
    [ "$(remote "ls $R/adni/stage330/boxes/GEO16_g{03,05,09,10}_*.npy | wc -l")" = 24 ] || halt "stage 330's cut regions are not all there"
""" + t[b:]
change('|| halt "only ${free:-?} GB free"', """|| halt "only ${free:-?} GB free"
    say "free disk: $free GB; jobs of the project that Run:ai lists as Running now: $(remote "runai training standard list --project nglazman 2>&1" | awk '$4 == "Running"' | wc -l) (its list can lag)\"""")
change('remote "mkdir $R/stage404 $R/adni/stage404"', 'remote "mkdir -p $R/stage404/trainer $R/adni/stage404"')
a, b = t.index("# round 1"), t.index("ended stage404_read.log 24")
t = t[:a] + """send burden-s416-l stage416_l.log "$GPU" job_train416.sh L $REGIONS
for g in $REGIONS; do send burden-s416-x-$g stage416_x_$g.log "$GPU" job_train416.sh X $g; done
bad=""; for j in l $(printf 'x_%s ' $REGIONS); do ended stage416_$j.log 96 || bad="$bad $j"; done
for j in l $(printf 'x_%s ' $REGIONS); do fetch logs/stage416_$j.log; done
case "$bad" in "" | " l") ;; *) case "$bad" in *" l"*) halt "training jobs$bad: neither arm is whole; the reading job is not sent" ;; esac ;; esac
[ -z "$bad" ] || say "training jobs$bad failed: that arm is not read, the other is (RULES.md)"
send burden-s416-read stage416_read.log "$CPU" job_read416.sh
""" + t[b:]
change("fetch stage404/{result,join}.json stage404/rule.txt", "fetch stage404/{result,gates,curves,memorise}.json stage404/rule.txt")
t = t.replace("404", "416").replace("stage 416's go416.sh by", "")
t = t.replace("every file the three job scripts name", "every file the training job names")
t = t.replace("from stage 416's go416.sh", "from stage 404's go404.sh")
Path("go416.sh").write_text(t)
print("wrote go416.sh")
