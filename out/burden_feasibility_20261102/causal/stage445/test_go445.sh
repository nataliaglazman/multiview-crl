#!/bin/bash
# Stage 445: go445.sh whole, start to end, with a made-up cluster (a local folder; ssh, scp and runai are stand-ins; nothing leaves this machine). After stage 438's test_go438.sh.   bash test_go445.sh WORK   (WORK: a new folder)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=$1; [ ! -e "$W" ] || { echo "$W exists"; exit 1; }; mkdir -p "$W"; bad=0
REAL="RULES.md RULES_ADD.md encode445.py score445.py second445.py check445.py job_train445.sh job_score445.sh"
fail() { echo "NOT AS IT SHOULD BE: $*"; bad=1; }
make() { # CASE: a made-up cluster and a copy of this folder
    T=$W/$1; R=$T/nfs/out/burden_feasibility_20261102; A=$R/adni; mkdir -p "$T"/{bin,s} "$A/logs" "$A/stage364/exports"
    for f in go445.sh frozen.sha256 frozen_add.sha256 $REAL; do cp "$HERE/$f" "$T/s/"; done; echo "made up" > "$T/s/approved.txt"
    sed "s#^HOST=aicheadnode REPO=[^ ]*#HOST=nowhere REPO=$T/nfs#" "$HERE/../stage368/resources.sh" > "$T/resources.sh"
    for s in 1 2 3; do for k in con ae; do echo x > "$A/stage364/exports/${k}_32x4_s${s}_step20000.npz"; echo run_$k$s > "$A/stage364/DONE_${k}_32x4_s$s"; mkdir -p "$A/runs/run_$k$s"; echo x > "$A/runs/run_$k$s/model.pt"; done; done
    python3 - "$T" <<'P'
import hashlib, re, sys
from pathlib import Path
T = Path(sys.argv[1]); R = T / "nfs/out/burden_feasibility_20261102"
def put(f):
    if not f.exists(): f.parent.mkdir(parents=True, exist_ok=True); f.write_text(str(f.name) + "\n")
    return hashlib.sha256(f.read_bytes()).hexdigest()[:12]
j, t = T / "s/job_score445.sh", T / "s/job_train445.sh"
def one(m):
    path = m[1].replace("$A", str(R / "adni")).replace("$D", str(R))
    return m[0] if "stage445/" in m[1] else f"check {m[1]} {put(Path(path) if path[0] == '/' else T / 'nfs' / path)}"
j.write_text(re.sub(r"^check ((?:\$|eval)\S+) \w{12}$", one, j.read_text(), flags=re.M))
t.write_text(re.sub(r"(?<= )(stage(?!445)\d+/[^ :]+):\w{12}", lambda m: f"{m[1]}:{put(R / m[1])}", t.read_text()))
P
    (cd "$T/s" && sha256sum go445.sh $REAL > tested.sha256)
    printf '#!/bin/bash\nwhile [[ $1 = -* ]]; do shift 2; done; shift\nif [ $# = 0 ]; then exec bash -s; else exec bash -c "$*"; fi\n' > "$T/bin/ssh"
    printf '#!/bin/bash\na=("$@"); cp "${a[-2]#nowhere:}" "${a[-1]#nowhere:}"\n' > "$T/bin/scp"
    printf '#!/bin/bash\nif [[ $* = *-BM* ]]; then echo Avail; echo 8000M; else echo Avail; echo 12397G; fi\n' > "$T/bin/df"
    cat > "$T/bin/runai" <<END
#!/bin/bash
# plan files: login_down (that many answers "not logged in"), refuse_NAME (that many refusals), lost_NAME (the job is made, but the answer is an error), fails (names), open (names)
T=$T; o=$A/stage445/out
less() { local n; n=\$(cat "\$1" 2> /dev/null || echo 0); [ "\$n" -gt 0 ] || return 1; echo \$((n - 1)) > "\$1"; }
if less "\$T/login_down"; then echo "error: not logged in"; exit 1; fi
if [ "\$3" = list ]; then echo "Workload a b Status"; cat "\$T/there" 2> /dev/null; exit 0; fi
n=\$4; cmd="\${!#}"; j=\${n#burden-s445-}; echo "\$j" >> "\$T/asked"; echo "\$*" >> "\$T/commands"
if less "\$T/refuse_\$j"; then echo "error: server busy"; exit 1; fi
grep -q "^\$n " "\$T/there" 2> /dev/null && { echo "error: already exists"; exit 1; }
echo "\$n x x Running" >> "\$T/there"
log=\$T/nfs/\$(grep -o 'out/[^ ]*\.log' <<< "\$cmd"); last="now JOB DONE \$j"
if [ \$j = score ]; then mkdir -p \$o; echo '{}' > \$o/result.json; echo words > \$o/result.txt; fi
grep -qx "\$j" "\$T/fails" 2> /dev/null && last="now JOB FAILED: made up"
grep -qx "\$j" "\$T/open" 2> /dev/null && last="now still training"
echo "\$last" >> "\$log"
[ -e "\$T/lost_\$j" ] && { echo "error: connection reset"; exit 1; }
exit 0
END
    chmod +x "$T"/bin/*
    PATH=$T/bin:$PATH bash -c 'type -p ssh runai scp' | grep -c "^$T/bin/" | grep -qx 3 || { echo "the stand-ins are not used"; exit 1; }
}
go() { PATH=$T/bin:$PATH INSIDE=1 S445_HERE=$T/s S445_RESOURCES=$T/resources.sh S445_WAIT=.02 S445_RETRY=1 S445_HOUR=${HOUR_:-12} S445_LONG=${LONG_:-1} "$@" bash "$T/s/go445.sh" > "$T/said" 2>&1 < /dev/null; }
check() { # WORDS NAMES
    sed 's/^20[0-9-]* [0-9:]* /  /' "$T/said" | cut -c1-230; local there; there=$(awk '{sub("burden-s445-", "", $1); printf "%s%s", s, $1; s = " "}' "$T/there" 2> /dev/null); echo "  on the cluster: ${there:-nothing}"
    [ "$there" = "$2" ] || fail "$(basename "$T"): jobs"; grep -qF -- "$1" "$T/said" || fail "$(basename "$T"): words '$1'"
    [ "$(sort "$T/s/submitted.txt" 2> /dev/null)" = "$(awk '{print $1}' "$T/there" 2> /dev/null | sort)" ] || fail "$(basename "$T"): submitted.txt is not what is on the cluster"
}
times() { [ "$(wc -l < "$T/asked")" = "$1" ] || fail "$(basename "$T"): $(wc -l < "$T/asked") sends, not $1"; }
ALL="d-s1 d-s2 d-s3"
echo "== all goes well"; make well; go; check " END" "$ALL score"; times 4; ls "$T/s/back" | tr '\n' ' '; echo; [ "$(ls "$T/s/back" | wc -l)" = 6 ] || fail "files brought back"
[ "$(grep -c -- "--gpu-devices-request 1 " "$T/commands")" = 4 ] || fail "one card each"; go; check " END" "$ALL score"; times 4
echo "== a send is refused twice"; make refused; echo 2 > "$T/refuse_d-s2"; go; check " END" "$ALL score"
echo "== a send answers with an error, but the job is there"; make lost; touch "$T/lost_d-s1"; go; check " END" "$ALL score"; times 4
echo "== the login is gone for a while"; make login; echo 3 > "$T/login_down"; go; check " END" "$ALL score"
echo "== a training job fails: nothing more is sent, also not on a second start"; make fail1; echo d-s2 > "$T/fails"; go; check "no good end: seed 2. Nothing more is sent" "$ALL"; go; check "no good end: seed 2" "$ALL"; times 3
echo "== a training job does not end"; make open; echo d-s3 > "$T/open"; go; check "no good end: seed 3" "$ALL"
echo "== the scoring job fails"; make score; echo score > "$T/fails"; go; check "the scoring job did not end well" "$ALL score"; go; times 4
echo "== refusals"; make refusals
expect() { echo "  $1: $(tail -n 1 "$T/said" | cut -c1-200)"; grep -qF -- "$2" "$T/said" || fail "$1"; [ ! -e "$T/there" ] || fail "$1: something was sent"; }
mv "$T/s/approved.txt" "$T/"; go; expect "without the approval" "Natalia's own yes is not noted"; go env DRY=1; expect "dry run" "DRY RUN PASSES"; [ ! -e "$R/stage445" ] || fail "the dry run"; mv "$T/approved.txt" "$T/s/"
for f in frozen.sha256 frozen_add.sha256 tested.sha256; do mv "$T/s/$f" "$T/"; go; expect "without $f" "STOPS: "; mv "$T/$f" "$T/s/"; done
for f in RULES.md RULES_ADD.md score445.py go445.sh; do cp "$T/s/$f" "$T/w"; echo "# changed" >> "$T/s/$f"; go; expect "a changed $f" "changed"; cp "$T/w" "$T/s/$f"; done
f=$R/stage301/warm.py; cp "$f" "$T/w"; echo x >> "$f"; go; expect "another trainer on the cluster" "not the checked files on the cluster"; cp "$T/w" "$f"
f=$A/runs/run_ae2/model.pt; mv "$f" "$T/w"; go; expect "a network of stage 364 is missing" "not the checked files on the cluster"; mv "$T/w" "$f"
[ $bad = 0 ] && echo "TEST GO 445 PASSES" || echo "TEST GO 445 FAILS"
