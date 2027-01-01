#!/bin/bash
# Stage 438: go438.sh whole, start to end, with a made-up cluster (a local folder; ssh, scp and runai are stand-ins; nothing leaves this machine). After stage 424's test_go424.sh.   bash test_go438.sh WORK   (WORK: a new folder)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }; mkdir -p "$W"; bad=0
REAL="RULES.md RULES_ADD.md saved438.txt check438.py read438.py inner438.py inner438.txt job_train438.sh job_read438.sh"
fail() { echo "NOT AS IT SHOULD BE: $*"; bad=1; }
make() { # CASE: a made-up cluster and a copy of this folder
    T=$W/$1; R=$T/nfs/out/burden_feasibility_20261102; A=$R/adni; mkdir -p "$T"/{bin,s} "$A/logs"
    for f in go438.sh frozen.sha256 frozen_add.sha256 $REAL; do cp "$HERE/$f" "$T/s/"; done
    sed "s#^HOST=aicheadnode REPO=[^ ]*#HOST=nowhere REPO=$T/nfs#" "$HERE/../stage368/resources.sh" > "$T/resources.sh"
    (cd "$T/s" # the files the go script asks for by checksum: made up here, and their checksums with them
        put() { mkdir -p "$(dirname "$1")"; [ -e "$1" ] || echo "$2" > "$1"; sha256sum "$1" | cut -c1-12; }
        grep -ohE 'stage[0-9a-z/_]+\.[a-z]+:[0-9a-f]{12}' job_train438.sh | grep -v '^stage438/' | sort -u | while IFS=: read -r f _; do s=$(put "$R/$f" "$f"); sed -i "s#$f:[0-9a-f]*#$f:$s#" job_train438.sh; done
        while read -r _ f _; do [[ $f == \$H* ]] && continue; g=${f/\$A/$A}; g=${g/\$D/$R}; [[ $g == /* ]] || g=$T/nfs/$g; s=$(put "$g" "$f"); echo "check $f $s"; done < <(grep '^check ' job_read438.sh) > ../checks
        { grep -v '^check ' job_read438.sh; cat ../checks; } > ../job; cp ../job job_read438.sh
        while read -r f _; do echo "$f $(put "$A/$f" "$f")"; done < "$HERE/saved438.txt" > saved438.txt
        while read -r f _; do echo "$f $(put "$R/$f" "$f")"; done < "$HERE/inner438.txt" > inner438.txt
        sha256sum go438.sh $REAL > tested.sha256)
    printf '#!/bin/bash\nwhile [[ $1 = -* ]]; do shift 2; done; shift\nif [ $# = 0 ]; then exec bash -s; else exec bash -c "$*"; fi\n' > "$T/bin/ssh"
    printf '#!/bin/bash\n# while the file cut holds a number above 0, a file that comes back is cut off\na=("$@"); s=${a[-2]#nowhere:} d=${a[-1]#nowhere:}; n=$(cat %s/cut 2> /dev/null || echo 0); cp "$s" "$d"; case "$d" in back/*) if [ "$n" -gt 0 ]; then echo $((n - 1)) > %s/cut; : > "$d"; fi ;; esac\n' "$T" "$T" > "$T/bin/scp"
    printf '#!/bin/bash\n# the cluster has room; this machine has 200 MB while the file full holds a number above 0\nif [[ $* = *-BM* ]]; then n=$(cat %s/full 2> /dev/null || echo 0); if [ "$n" -gt 0 ]; then echo $((n - 1)) > %s/full; echo Avail; echo 200M; exit; fi; echo Avail; echo 8000M; else echo Avail; echo 12397G; fi\n' "$T" "$T" > "$T/bin/df"
    cat > "$T/bin/runai" <<END
#!/bin/bash
# plan files: login_down (a number: that many answers more are "not logged in"), refuse_NAME (a number of refusals), lost_NAME (the job is made, but the answer is an error), fails (names), open (names)
T=$T; o=$A/stage438
less() { local n; n=\$(cat "\$1" 2> /dev/null || echo 0); [ "\$n" -gt 0 ] || return 1; echo \$((n - 1)) > "\$1"; }
if less "\$T/login_down"; then echo "error: not logged in"; exit 1; fi
if [ "\$3" = list ]; then echo "Workload a b Status"; cat "\$T/there" 2> /dev/null; exit 0; fi
n=\$4; cmd="\${!#}"; j=\${n#burden-s438-}; echo "\$j" >> "\$T/asked"
if less "\$T/refuse_\$j"; then echo "error: server busy"; exit 1; fi
grep -q "^\$n " "\$T/there" 2> /dev/null && { echo "error: already exists"; exit 1; }
echo "\$n x x Running" >> "\$T/there"; echo "\$n :: \$cmd" >> "\$T/commands"
# "names after a send": what submitted.txt holds while the job is being made
grep -qx "\$n" "\$T/s/submitted.txt" && echo "\$n written before it was sent" >> "\$T/early"
mkdir -p "\$o/curves"; log=\$T/nfs/\$(grep -o 'out/[^ ]*\.log' <<< "\$cmd"); last="now JOB DONE \$j; inner layer saved"
IFS=- read -r m s i <<< "\$j"
if [ \$m = read ]; then for f in result join gates inner; do echo '{}' > \$o/\$f.json; done; echo words > \$o/rule.txt; echo inner > \$o/inner.txt; echo "now INNER READ" > "\$log"; else echo '{}' > "\$o/curves/\${m^^}_\${s}_s\$i.json"; fi
grep -qx "\$j" "\$T/fails" 2> /dev/null && last="now JOB FAILED hour limit: made up"
grep -qx "\$j" "\$T/open" 2> /dev/null && last="now still training"
echo "\$last" >> "\$log"
[ -e "\$T/lost_\$j" ] && { echo "error: connection reset"; exit 1; }
exit 0
END
    chmod +x "$T"/bin/*
    PATH=$T/bin:$PATH bash -c 'type -p ssh runai scp' | grep -c "^$T/bin/" | grep -qx 3 || { echo "the stand-ins are not used"; exit 1; }
}
go() { PATH=$T/bin:$PATH INSIDE=1 S438_HERE=$T/s S438_RESOURCES=$T/resources.sh S438_WAIT=.02 S438_RETRY=1 S438_HOUR=${HOUR_:-12} S438_LONG=${LONG_:-1} "$@" bash "$T/s/go438.sh" > "$T/said" 2>&1 < /dev/null; }
check() { # WORDS NAMES: what must be said, and which jobs must be there, each made once, in order
    grep -v ' sent burden\| JOB DONE ' "$T/said" | sed 's/^20[0-9-]* [0-9:]* /  /' | cut -c1-260
    local there; there=$(awk '{sub("burden-s438-", "", $1); printf "%s%s", s, $1; s = " "}' "$T/there" 2> /dev/null); echo "  on the cluster: ${there:-nothing}"
    [ "$there" = "$2" ] || fail "$(basename "$T"): jobs"; grep -qF -- "$1" "$T/said" || fail "$(basename "$T"): words '$1'"
    [ ! -e "$T/early" ] || fail "$(cat "$T/early")"
    [ "$(sort "$T/s/submitted.txt" 2> /dev/null)" = "$(awk '{print $1}' "$T/there" 2> /dev/null | sort)" ] || fail "$(basename "$T"): submitted.txt is not what is on the cluster"
}
ALL="t-a-42 ae-a-42 t-b-42 ae-b-42 t-a-1 ae-a-1 t-b-1 ae-b-1"
echo "== all goes well"; make well; go; check " END" "$ALL read"; ls "$T/s/back" | tr '\n' ' ' | fold -w 200; echo; [ "$(ls "$T/s/back" | wc -l)" = 23 ] || fail "files brought back"
grep -o 'job_[a-z0-9.]* .*>>' "$T/commands" | cut -c1-60; go; check " END" "$ALL read"; echo "  started again: $(wc -l < "$T/asked") sends in all"; [ "$(wc -l < "$T/asked")" = 9 ] || fail "sent again"
echo "== two sends are refused twice"; make refused; echo 2 > "$T/refuse_t-b-42"; echo 2 > "$T/refuse_read"; go; check " END" "$ALL read"; [ "$(grep -c "t-b-42" "$T/asked")" = 3 ] || fail "tries"
echo "== a send answers with an error, but the job is there"; make lost; touch "$T/lost_ae-a-42"; go; check " END" "$ALL read"; [ "$(grep -c "ae-a-42" "$T/asked")" = 1 ] || fail "sent twice"
echo "== the login is gone for a while"; make login; echo 4 > "$T/login_down"; go; check " END" "$ALL read"
echo "== the login does not come back within the hour; later it does"; make login_long; echo 999 > "$T/login_down"; HOUR_=3 go; check "STOPS: not sent: T_a_42 AE_a_42 T_b_42 AE_b_42 T_a_1 AE_a_1 T_b_1 AE_b_1" ""; echo 0 > "$T/login_down"; go; check " END" "$ALL read"
echo "== a send fails for the whole hour; the others go on"; make never; echo 99 > "$T/refuse_ae-b-42"; HOUR_=3 go; check "STOPS: not sent: AE_b_42" "t-a-42 ae-a-42 t-b-42 t-a-1 ae-a-1 t-b-1 ae-b-1"; echo 0 > "$T/refuse_ae-b-42"; go; check " END" "t-a-42 ae-a-42 t-b-42 t-a-1 ae-a-1 t-b-1 ae-b-1 ae-b-42 read"
echo "== two runs fail; the splits are read with what is left"; make fail2; printf 't-a-1\nae-b-42\n' > "$T/fails"; go; check " END" "$ALL read"; go; check " END" "$ALL read"; [ "$(wc -l < "$T/asked")" = 9 ] || fail "a failed job was sent again"
echo "== no T run ends well"; make not; printf 't-a-1\nt-a-42\nt-b-1\nt-b-42\n' > "$T/fails"; go; check "no split has a run of both models; nothing is read" "$ALL"
echo "== a run does not end"; make open; echo ae-b-1 > "$T/open"; go; check "no end yet: AE_b_1; nothing is read" "$ALL"; echo "now JOB DONE at last" >> "$A/logs/stage438_ae_b_1.log"; go; check " END" "$ALL read"
echo "== the reading job fails"; make read; echo read > "$T/fails"; go; check "STOPS: the reading job" "$ALL read"
echo "== this machine's disk is full before a send and before a fetch, and two files come back cut off"; make disk; echo 2 > "$T/full"; echo 2 > "$T/cut"; go; check " END" "$ALL read"; [ "$(grep -c "waiting for 1 GB" "$T/said")" = 1 ] && [ -z "$(find "$T/s/back" -size 0)" ] && [ "$(ls "$T/s/back" | wc -l)" = 23 ] || fail "the full disk"
make disk2; echo ae-b-1 > "$T/open"; go; rm "$T/open"; echo "now JOB DONE at last" >> "$A/logs/stage438_ae_b_1.log"; echo 3 > "$T/full"; go; check "there is room again" "$ALL read"; [ -z "$(find "$T/s/back" -size 0)" ] || fail "a cut-off file"
echo 99 > "$T/cut"; go; check "not brought back whole: stage438/result.json" "$ALL read"
echo "== refusals"
make refusals; expect() { local said; said=$(tail -n 1 "$T/said" | cut -c1-220); echo "  $1: $said"; [[ $said == *"$2"* ]] || fail "$1"; [ ! -e "$T/there" ] || fail "$1: something was sent"; }
go env DRY=1; expect "dry run" "DRY RUN PASSES"; [ "$(grep -c "would send" "$T/said")" = 9 ] && [ ! -e "$R/stage438" ] && [ ! -s "$T/s/submitted.txt" ] || fail "the dry run"
for f in frozen.sha256 frozen_add.sha256 tested.sha256; do mv "$T/s/$f" "$T/"; go; expect "without $f" "STOPS: "; mv "$T/$f" "$T/s/"; done
for f in RULES.md RULES_ADD.md read438.py go438.sh; do cp "$T/s/$f" "$T/w"; echo "# changed" >> "$T/s/$f"; go; expect "a changed $f" "changed"; cp "$T/w" "$T/s/$f"; done
f=$R/stage404/warm.py; cp "$f" "$T/w"; echo x >> "$f"; go; expect "another trainer on the cluster" "not the checked files on the cluster"; cp "$T/w" "$f"
f=$A/stage418n2/b/bank_n4_96/test_t1.npy; cp "$f" "$T/w"; echo x >> "$f"; go; expect "other scans on the cluster" "not the checked files on the cluster"; cp "$T/w" "$f"
echo 1 > "$T/login_down"; go env DRY=1; expect "dry run without a login" "Run:ai does not answer"
S438_HERE=$T/s bash "$T/s/go438.sh" dry > "$T/said" 2>&1; expect "a word after the script" "no arguments"
echo "burden-s438-t-a-42 x x Running" > "$T/there"; go; echo "  a job of that name that is not ours: $(tail -n 1 "$T/said" | cut -c1-200)"; grep -q "this script never sent it" "$T/said" && [ ! -e "$T/asked" ] || fail "a stranger's job"
[ $bad = 0 ] && echo "TEST GO 438 PASSES" || echo "TEST GO 438 FAILS"
