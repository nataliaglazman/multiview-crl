"""Writes the checksums into job_train450.sh and job_style450.sh, and writes job_read450.sh (from stage 404's reading job) and go450.sh (from stage 438's), by exact, counted replacements.   python make_jobs450.py"""
import hashlib
import re
from pathlib import Path

sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12]
C = Path("..")
own = lambda *f: " ".join(f"stage450/{x}:{sha(x)}" for x in f)


def swapped(t, pairs):
    for old, new, *count in pairs:
        assert t.count(old) == (count or [1])[0], (old, t.count(old))
        t = t.replace(old, new)
    return t


TRAIN = own("RULES.md", "check450.py", "whole450.py", "warm.py", "saved450.txt") + (" stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04"
         " stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec")
STYLE = own("RULES.md", "warm.py", "style450.py") + " stage420/style420.py:d836fdfe36e7 stage384/export384.py:45f8d9f841ec adni/stage384/ids.npy:4536ed32a42e"
for f, key, value in (("job_train450.sh", "@TRAIN@", TRAIN), ("job_style450.sh", "@STYLE@", STYLE)):
    t = Path(f).read_text()
    t, n = re.subn(r"^for pair in .*?; do$", f"for pair in {value}; do", t, flags=re.M)
    assert n == 1, f
    Path(f).write_text(t)

r = (C / "stage404/job_read404.sh").read_text()
assert sha(C / "stage440/mem440.py") == "05fd3e073a03" and sha(C / "stage424_faint/faint424.py") == "5cdae41c7417" and sha(C / "stage420/read420.py") == "fe8cf463afd5"
checks = "".join(f"check $H/{f} {sha(f)}\n" for f in ("RULES.md", "known450.json", "saved450.txt", "read450.py")) + "".join(f"check {f} {s}\n" for f, s in (
    ("$D/stage440/mem440.py", "05fd3e073a03"), ("$D/stage222/memorisation.py", "ae0cecd5ed06"), ("$D/stage222/seed_stability.py", "daf32adad324"), ("$D/stage420/read420.py", "fe8cf463afd5"), ("$D/stage415/read415.py", "d5570978c631"),
    ("$D/stage406/read406.py", "6a46f8b67c24"), ("$D/stage400/read400.py", "3bec8d4ddf11"), ("$D/stage424_faint/faint424.py", "5cdae41c7417"), ("$D/stage424_faint/groups419.json", "141ee0db53dd"),
    ("$D/stage418k/levels_real418.py", "5dd291c00d8e"), ("$A/stage418d/local/own.npz", "a56133dc16d5"), ("$A/stage384/local/people.npz", "ed14c1d7d228")))
r = swapped(r, [
    ("# Stage 404, last job, one CPU job (rules: causal/stage404/RULES.md): the tuned contrastive model's codes read with stage 384's reader beside today's and the tuned autoencoder's. Nothing is trained; written by make_jobs404.py.",
     "# Stage 450, last job, one CPU job (rules: causal/stage450/RULES.md): the 512 numbers before a throwaway matching network, against tuned contrastive and the tuned autoencoder. Nothing is trained; written by make_jobs450.py."),
    ("adni/stage404", "adni/stage450", 2), ("H=$D/stage404", "H=$D/stage450"), ("START stage 404 read", "START stage 450 read"), (f"check $H/RULES.md 8fe9b5713b4b\n", checks), (f"check $H/read404.py {sha(C / 'stage404/read404.py')}\n", ""),
    ("PYTHONPATH=$H:$D/stage384", "PYTHONPATH=$H:$D/stage420:$D/stage415:$D/stage406:$D/stage400:$D/stage440:$D/stage424_faint:$D/stage384"),
    ("{'read404': 'stage404', ", "{'read450': 'stage450', 'read420': 'stage420', 'read406': 'stage406', 'mem440': 'stage440', 'faint424': 'stage424_faint', "), ('"$H/read404.py"', '"$H/read450.py"')])
i = r.index("for s in 42 1 2; do [ -s \"$O/DONE_final")
r = swapped(r[:i], [("grep -v '^ARM\\|^GRAM\\|^BIAS'", "grep -v '^ARM\\|^GRAM\\|^BIAS\\|^READ \\|^STYLE \\|^AGREE '")]) + r"""for s in 42 1 2; do [ -s "$O/DONE_H_s$s" ] || stop "the run of seed $s is not done"; done
grep -q "^STYLE COMPLETE" "$O/logs/style.log" 2> /dev/null || stop "the changed scans' codes are not there"
while read -r f sum; do [ "$(sha256sum "$A/$f" 2> /dev/null | cut -c1-12)" = "$sum" ] || stop "$f is not the saved one"; done < "$H/saved450.txt"
step join join "$O" "$A"
step prepare prepare "$O" "$A"
step arms arms "$O" --jobs 14
step own own "$O" --function "$D/stage418k/levels_real418.py" --jobs 14
step memorise memorise "$O" "$A" --jobs 14
step agree agree "$O" "$A" --jobs 14
step stylereads style "$O" --jobs 14
step bias bias "$O" --jobs 14
rm -f "$O/result.json" "$O/rule.txt"
step result result "$O"
clean "$O"/*.json "$O/rule.txt" "$O"/curves/*.json "$O"/logs/{join,prepare,arms,own,memorise,agree,stylereads,bias,result}.log
echo "$(date '+%F %T') JOB DONE reading"
"""
assert "404" not in r.replace("stage404/job", ""), [x for x in r.splitlines() if "404" in x]
Path("job_read450.sh").write_text(r)

g = (C / "stage438/go438.sh").read_text()
assert sha(C / "stage438/go438.sh") == "f08eca3e5c74"
g = g.replace("S438_", "S450_").replace("stage438", "stage450").replace("s438", "s450").replace("go438", "go450").replace("438.sh", "450.sh").replace("saved438.txt", "saved450.txt").replace("Stage 438", "Stage 450").replace("stage 438", "stage 450")
g = swapped(g, [
    ("(rules: RULES.md, frozen; RULES_ADD.md, frozen): sends the eight training jobs, each once, waits for them, then sends the one reading job, once.", "(rules: RULES.md, frozen): sends the three training jobs, each once; when all three are done the job on changed scans, once; then the reading job, once. Only after Natalia's yes on a card."),
    ("# It refuses to start without frozen.sha256, frozen_add.sha256 and tested.sha256", "# It refuses to start without frozen.sha256 and tested.sha256"),
    ("its split is then read with the copy that is left (RULES.md)", "nothing is then read"),
    ("for f in frozen.sha256 frozen_add.sha256; do", "for f in frozen.sha256; do"),
    ('FILES="RULES.md RULES_ADD.md saved450.txt check438.py read438.py inner438.py inner438.txt job_train450.sh job_read450.sh"', 'FILES="RULES.md saved450.txt known450.json warm.py whole450.py check450.py style450.py read450.py job_train450.sh job_style450.sh job_read450.sh"'),
    ('RUNS="T_a_42 AE_a_42 T_b_42 AE_b_42 T_a_1 AE_a_1 T_b_1 AE_b_1"', 'RUNS="42 1 2"'),
    ('name_of() { local x=${1,,}; echo "burden-s450-${x//_/-}"; }', 'name_of() { echo "burden-s450-h-$1"; }'),
    ('log_of() { echo "stage450_${1,,}.log"; }', 'log_of() { echo "stage450_h_$1.log"; }'),
    ("""[[ $name = *-read ]] || [ "$(grep -vc -- '-read$' submitted.txt)" -lt 8 ] || halt "the eight training runs are used up\"""", """[[ $name = *-read ]] || [ "$(grep -vc -- '-read$' submitted.txt)" -lt 4 ] || halt "the three training runs and the job on changed scans are used up\""""),
    ("""grep -ohE 'stage[0-9a-z/_]+\\.[a-z]+:[0-9a-f]{12}' job_train450.sh |""", """grep -ohE '(adni/)?stage[0-9a-z/_]+\\.[a-z]+:[0-9a-f]{12}' job_train450.sh job_style450.sh |"""),
    ("""        sed "s#^#$D/#" inner438.txt; sed "s#^#$D/adni/#" saved450.txt; }""", """        sed "s#^#$D/adni/#" saved450.txt; }"""),
])
i, j = g.index('unsent=""; for x in $RUNS'), g.index("send burden-s450-read")
g = g[:i] + '''unsent=""; for x in $RUNS; do send "$(name_of $x)" "$(log_of $x)" "$GPU" job_train450.sh $x || unsent="$unsent $x"; done
[ -z "$unsent" ] || halt "not sent:$unsent. Those that were sent go on by themselves; run this script again to send the rest"
bad=""; for x in $RUNS; do ended "$(log_of $x)" "$LONG" || bad="$bad $x"; done
for x in $RUNS; do fetch "logs/$(log_of $x)" "stage450/curves/H_s$x.json"; done
[ -z "$bad" ] || halt "no good end:$bad; nothing is read"
send burden-s450-style stage450_style.log "$GPU" job_style450.sh || halt "the job on changed scans is not sent; run this script again"
ended stage450_style.log 24 || { fetch logs/stage450_style.log; halt "the job on changed scans"; }
fetch logs/stage450_style.log stage450/style_report.json
''' + g[j:]
g = swapped(g, [("fetch logs/stage450_read.log stage450/gates.json; halt", "fetch logs/stage450_read.log; halt"), ("fetch stage450/{result,join,gates}.json stage450/rule.txt", "fetch stage450/{result,join}.json stage450/rule.txt")])
k = g.index('[ -n "${DRY:-}" ] || if grep -q "INNER READ"')
g = g[:k] + g[g.index("\n", k) + 1:]
assert "438" not in g and "inner" not in g.lower(), [x for x in g.splitlines() if "438" in x or "inner" in x.lower()]
Path("go450.sh").write_text(g)
print("written;", " ".join(f"{f} {sha(f)}" for f in ("RULES.md", "warm.py", "check450.py", "style450.py", "read450.py", "job_train450.sh", "job_style450.sh", "job_read450.sh", "go450.sh")))
