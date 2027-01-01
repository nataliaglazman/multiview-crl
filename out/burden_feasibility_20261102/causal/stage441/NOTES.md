# Stage 441: the same people, seen by one network and new to another: does memorising hide part of contrastive's lead?

**STATUS: DONE, read 29 Dec 2026 22:12 GMT. All gates pass. VERDICT: CANNOT TELL.** One processor-only job, `burden-s441`, sent once at 22:08; numbers in `out/rule.txt`.

- **Verdict, splits a and b, both scans:** extra cost T - AE +.0027 [-.0057, +.0110] (a +.0107, b -.0052). The upper end misses the .01 line by .001, and the splits have opposite signs.
- **One scan (second, no verdict):** -.0034 [-.0104, +.0036]: IT DOES NOT, BY THIS ROUTE.
- **Described, all three splits:** both scans +.0046 [-.0029, +.0112]; one scan -.0016 [-.0080, +.0041].
- **T's own cost is not above 0:** both scans, a and b -.0015 [-.0137, +.0098]. No sign that a reader taught on trained-on people is worse for T.
- **With about 218 teachers there is no lead to hide, both scans:** T - AE, a and b, -.001 [-.008, +.005] taught on new people, -.004 [-.010, +.003] on trained-on people, +.008 [-.001, +.016] on all 710. One scan: +.008, +.012, +.039 [+.032, +.046].
- **The new networks memorise as the paper's do:** own-part drop (two seeds) T .315 to .335, AE .012 to .025; the paper's split measured the same way T .298, .350, AE .004, .018.
- **Gates:** stage 440's N readings again exactly; second program within 3.7e-10; shuffled people at most -.006. No departures from the rules.
- **Limit, seen in the rehearsal:** with both scans the test may lean against finding harm (last point below), by an unknown amount.
Rules: `RULES.md` (frozen 17:00:57 GMT, before any code) and `RULES_ADD.md`. Approved by Natalia 29 Dec 2026 16:58 GMT ("Sure"): ONE processor-only job, once, no training.

- **People, counted before freezing (counts only):** P, A and B hold 272 each, 0 trained on by their own split's networks, 272 of 272 by each other split's. The rules' groups hold wholly.
- **Files:** `mem441.py` (drops, readings, rule), `second441.py` (second program: own look-up of people, scikit-learn's ridge, people redrawn one by one), `job441.sh`, `fixed.txt` (checksums, by `make441.sh`), `go441.sh` (waits, writes the new codes' checksums down before any score, sends once, fetches; log `wait.log`).
- **Rehearsal:** `trial441.sh` runs the job itself in a made-up checkout (`world441.py`), log `trial441.log`; `test_go441.sh` runs the go script with a made-up cluster, log `test_go441.log`. Two earlier tries stopped on my own mistakes: a wrong dictionary key in the drops, and a variable in the rehearsal script that kept spoilt files from being put back.
- **Seen in the rehearsal, before any real reading: the test leans a little against finding harm.** In the made-up world where contrastive memorises people but its anatomy is untouched, the extra cost with both scans is -.007 [-.008, -.006], not 0 (one scan: +.002).
  So a real extra cost near 0 with both scans could hide a small harm of about that size. The size depends on how the world was made, so it corrects nothing; the rules and lines stay.
