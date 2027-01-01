"""Writes job_read442.sh from stage 404's reading job (its head: the checksums and paths).   python make_read442.py   (in causal/stage442)"""
import hashlib
import re
from pathlib import Path

sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
t = Path("../stage404/job_read404.sh").read_text()
head = re.sub(r"^check \$H/(\S+) \w+\n", "", t[: t.index("step() {")], flags=re.M)
for old, new in ((re.search(r"^# Stage 404, last job.*$", head, flags=re.M)[0], "# Stage 442, the ADNI reading job, on processors only (rules: causal/stage442/RULES.md; described only): the new networks' codes read with stage 384's reader beside the ones they started from. Written by make_read442.py."),
                 ("adni/stage404 on the cluster", "adni/stage442 on the cluster"), ("O=$D/adni/stage404 H=$D/stage404", "O=$D/adni/stage442 H=$D/stage442"), ("START stage 404 read", "START stage 442 read"),
                 ("for m, d in {'read404': 'stage404',", "for m, d in {'read442': 'stage442',"),
                 ('mkdir -p "$O/logs"', f"check $H/RULES.md {sha('RULES.md')}\ncheck $H/read442.py {sha('read442.py')}\n" + 'mkdir -p "$O/logs"')):
    assert head.count(old) == 1, old
    head = head.replace(old, new)
assert "404" not in head
Path("job_read442.sh").write_text(head + r"""step() { # NAME COMMAND ARGS...
    local name=$1; shift
    python "$H/read442.py" "$@" > "$O/logs/$name.log" 2>&1 || stop "$name: $(grep -v '^ARM\|^GRAM\|^BIAS' "$O/logs/$name.log" | tail -n 1 | cut -c1-300)"
    echo "$(date '+%F %T') $name: $(tail -n 1 "$O/logs/$name.log" | cut -c1-600)"
}
[ -s "$A/stage384/local/people.npz" ] || stop "stage 384's people are not there"
step read_join join "$O" "$A"
step read_prepare prepare "$O" "$A"
step read_arms arms "$O" --jobs 14
step read_bias bias "$O" --jobs 14
step read_result result "$O" "$A"
clean "$O"/{copies,result}.json "$O/table.txt" "$O"/logs/read_{join,prepare,arms,bias,result}.log
echo "$(date '+%F %T') JOB DONE reading"
""")
