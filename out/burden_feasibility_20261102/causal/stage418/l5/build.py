"""Attempt L's files with one more arm, 5: the second task without the match (its loss times 0; batches, moves, start and everything else as arm 2). Attempt L's own files are not touched."""
import hashlib
from pathlib import Path

S = Path(__file__).resolve().parent
L = S.parent / "l1"


def once(text, a, b):
    assert text.count(a) == 1, (a, text.count(a))
    return text.replace(a, b)


for f in ("aim418.py", "targets418.py", "fly418.py", "local415.py"):
    (S / f).write_bytes((L / f).read_bytes())
w = once((L / "warm.py").read_text(), "            if halves is not None:\n                loss = loss + terms[\"half\"]", "            loss = 0.0 * loss  # stage 418, arm 5: the match is measured, not trained\n            if halves is not None:\n                loss = loss + terms[\"half\"]")
(S / "warm.py").write_text(w)
r = (L / "runl418.py").read_text()
r = once(r, "f08825ef319e", hashlib.sha256(w.encode()).hexdigest()[:12])
r = once(r, "_small256w([04])_c512", "_small256w([0])_nomatch_c512")
r = once(r, "if found and not float(found[1]) >= HALF_RIGHT else None", "if False else None")
(S / "runl418.py").write_text(r)
j = (L / "job_train418p.sh").read_text()
j = once(j, 'case "$ARM" in 1) TAG=aimlocal418_small256w4 IN=local ;; 2) TAG=aimlocal418_small256w0 IN=local ;; 3) TAG=aimplain418_small256w4 IN=plain ;;', 'case "$ARM" in 5) TAG=aimlocal418_small256w0_nomatch IN=local ;;')
j = once(j, "[ $ARM = 2 ] && S=", "S=").replace("H=$D/stage418p ", "H=$D/stage418p5 ").replace("frozen_p.sha256", "frozen_p5.sha256").replace("stage418p/job_train418p.sh ARM SEED     ARM: 1 match, small matches and aim; 2 one match and aim; 3 as 1, plain patterns as targets", "stage418p5/job_train418p5.sh 5 SEED     the second task alone, the match measured but not trained")
(S / "job_train418p5.sh").write_text(j)
print("BUILT")
