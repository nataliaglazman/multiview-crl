"""Stage 259, the move to CREATE (19 Dec): lets wait.sh, interim.sh and progress.sh follow the run where it is
(cluster.env: CREATE by default, Run:ai or a stand-in when set from outside). Applied once on 19 Dec 01:10, with none
of the three running (bash reads a running script as it goes):

    python causal/stage259/create/patch_watchers.py

Nothing that trains or scores changes. summary.py only lists the CREATE job's starts as well. One line was added to
wait.sh by hand afterwards (01:12): on CREATE the 600-minute quiet rule does not end the watcher, the queue does.
"""

from pathlib import Path

S = Path(__file__).resolve().parents[1]


def patch(name, pairs):
    path = S / name
    text = path.read_text()
    for old, new in pairs:
        assert text.count(old) == 1, (name, text.count(old), old[:70])
        text = text.replace(old, new)
    path.write_text(text)
    print("patched", name)


WHERE = 'HERE=$(cd "$(dirname "$0")" && pwd)\n'
ENV = '. "$HERE/cluster.env" # HOST, R, SSH_EXTRA, TAGS: where the run is (CREATE since 19 Dec)\n'

patch("wait.sh", [
    ("# Stage 259 (rules in causal/stage259/NOTES.md): follows the two A100 jobs, polling every 10 minutes.\n",
     "# Stage 259 (rules in causal/stage259/NOTES.md): follows the A100 jobs, polling every 10 minutes.\n"),
    ("# It ends when all 90 blocks are DONE; on a traceback; when both job logs say the job ended; or when no block log has\n"
     "# changed for QUIET minutes (default 600: a moved job can wait hours for an A100) on two polls in a row.\n"
     "# Run:ai's phase is only printed: it can say Failed for a running job (2 Dec, burden-s106).\n",
     "# It ends when all 90 blocks are DONE; on a traceback; when the jobs have ended (Run:ai: every job log says so; CREATE:\n"
     "# no job named s259-c runs or waits, on two polls in a row); or when no block log has changed for QUIET minutes\n"
     "# (default 600: a moved job can wait hours for an A100) on two polls in a row.\n"
     "# Run:ai's phase is only printed: it can say Failed for a running job (2 Dec, burden-s106).\n"
     "# Where the run is comes from cluster.env (CREATE since 19 Dec 01:06; the first 16 blocks were trained on Run:ai).\n"),
    ('cd "$(dirname "$0")/../../../.."\n', WHERE + 'cd "$(dirname "$0")/../../../.."\n'),
    ("HOST=${HOST:-aicheadnode}\nR=${R:-/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102}\n", ENV),
    ('remote() { if [ "$HOST" = local ]; then bash -c "$1"; else ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$1"; fi; }',
     '# shellcheck disable=SC2086\n'
     'remote() { if [ "$HOST" = local ]; then bash -c "$1"; else ssh -o BatchMode=yes -o ConnectTimeout=30 $SSH_EXTRA "$HOST" "$1"; fi; }'),
    ('else scp -q -o BatchMode=yes "$HOST:$R/$f" "$to/"; fi',
     'else scp -q -o BatchMode=yes $SSH_EXTRA "$HOST:$R/$f" "$to/"; fi'),
    ("""phase() {
    [ "$HOST" = local ] && { echo local; return; }
    remote "runai training standard describe $1 --project nglazman 2> /dev/null | awk '/^Phase:/{print \\$2}'"
}
""",
     """phases() { # what the cluster says of the jobs; only printed
    local t
    case "$HOST" in
        local) echo local ;;
        create) remote "squeue -h -u \\$USER -n s259-c -o '%T %N, %L left'" 2> /dev/null | tr '\\n' ';' ;;
        *)
            for t in $TAGS; do
                remote "runai training standard describe burden-s259-$t --project nglazman 2> /dev/null | awk '/^Phase:/{print \\$2}'"
            done | tr '\\n' ' '
            ;;
    esac
}
"""),
    ("""    for tag in a b; do
        fetch "logs/stage259_$tag.log" "$S/logs" 2> /dev/null
        [ "$HOST" = local ] && continue
        remote "runai training standard describe burden-s259-$tag --project nglazman 2>&1" > "$S/logs/describe_$tag.txt"
    done
""",
     """    for tag in a b c; do
        fetch "logs/stage259_$tag.log" "$S/logs" 2> /dev/null
    done
    case "$HOST" in
        local) ;;
        create) # each CREATE job's own output (node, GPU, preflight) and the scheduler's record of the jobs
            for n in $(remote "cd $R/logs && ls stage259_create_*.out 2> /dev/null"); do
                fetch "logs/$n" "$S/logs" 2> /dev/null
            done
            remote "sacct -n -X --name=s259-c -S 2026-12-19 -o jobid,state,start,end,elapsed,nodelist%30" > "$S/logs/create_sacct.txt" 2> /dev/null
            ;;
        *)
            for tag in $TAGS; do
                remote "runai training standard describe burden-s259-$tag --project nglazman 2>&1" > "$S/logs/describe_$tag.txt"
            done
            ;;
    esac
"""),
    ("""echo "pods=$(for t in a b; do grep -c "stage 259 job on" stage259_$t.log 2> /dev/null || true; done | tr "\\n" " ")\"""",
     """echo "pods=$(for t in '$TAGS'; do grep -c "stage 259 job on" stage259_$t.log 2> /dev/null || true; done | tr "\\n" " ")\""""),
    ("""echo "ended=$(for t in a b; do tail -1 stage259_$t.log 2> /dev/null | grep -c "stage 259 job ended"; done | tr "\\n" " ")\"
""",
     """echo "ended=$(for t in '$TAGS'; do tail -1 stage259_$t.log 2> /dev/null | grep -c "stage 259 job ended"; done | tr "\\n" " ")\"
q=$(squeue -h -u "$USER" -n s259-c -o "%T" 2> /dev/null) && echo "queue=$(echo "${q:-none}" | tr "\\n" " ")\"
"""),
    ("seen=\" \"\nquiet=0\n", "seen=\" \"\nquiet=0\nidle=0\n"),
    ("""        "$(phase burden-s259-a) $(phase burden-s259-b); pod starts $(value pods); newest: $(value newest)\"""",
     """        "$(phases); job starts $(value pods); newest: $(value newest)\""""),
    ("""    [ "$ended" = "1 1 " ] && { echo "both jobs have ended with $done_n of 90 blocks"; break; }
""",
     """    if [ "$HOST" = create ]; then
        if [ "$(value queue)" = "none " ]; then idle=$((idle + 1)); else idle=0; fi
        [ "$idle" -ge 2 ] && { echo "no CREATE job runs or waits, on two polls in a row, with $done_n of 90 blocks"; break; }
    elif [ "$ended" = "$(for _ in $TAGS; do printf '1 '; done)" ]; then
        echo "the jobs have ended with $done_n of 90 blocks"
        break
    fi
"""),
])
patch("interim.sh", [
    ('cd "$(dirname "$0")/../../../.."\n', WHERE + 'cd "$(dirname "$0")/../../../.."\n'),
    ("HOST=${HOST:-aicheadnode}\nR=${R:-/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102}\n", ENV),
    ('remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$1"; }',
     '# shellcheck disable=SC2086\nremote() { ssh -o BatchMode=yes -o ConnectTimeout=30 $SSH_EXTRA "$HOST" "$1"; }'),
])
patch("progress.sh", [
    ('cd "$(dirname "$0")/../../../.."\n', WHERE + 'cd "$(dirname "$0")/../../../.."\n'),
    ("HOST=${HOST:-aicheadnode}\nR=${R:-/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102}\n", ENV),
    ('ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "cd $R/runs',
     '# shellcheck disable=SC2086\nssh -o BatchMode=yes -o ConnectTimeout=30 $SSH_EXTRA "$HOST" "cd $R/runs'),
])
patch("summary.py", [
    ('    for tag in "ab":', '    for tag in "abc":'),
    ("""    print("gate G3 (A100s only, every move reported) is read from the jobs' pod tables: logs/describe_a.txt, describe_b.txt")""",
     """    print("gate G3 (A100s only, every move reported) is read from the jobs' records: logs/runai_describe_*.txt (Run:ai, jobs a and b), create_sacct.txt (CREATE, job c)")"""),
])
