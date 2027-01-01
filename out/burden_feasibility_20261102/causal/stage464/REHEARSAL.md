# Stage 464: tests and rehearsal (30 Dec 2026, all on made-up scans or people; before the freeze)

- `runtest.sh`: the small matches against a plain loop at the real size; weight 0 gives stage 276's network bit for bit; the small matches are learned; the share is measured.
- `trialt464.sh`, the training job itself: killed after a save and continued = unbroken, bit for bit; gates P, M and T; too slow, other loss, other settings, other boxes and changed rules stop it.
- `trial464r.sh`, the ADNI scoring job itself (world "ahead"): readings, bias, second program; seven spoilt inputs stop it. Worlds "same" and "behind" were not run.
- `test_export463.py` and `test_score463.py` with this stage's list: all pass.
- `rehearse463.sh` with this list at full size (1,354 people): export, restart, one code gone, changed list; scoring, bias, second program; the spoilt runs behave as in stage 463.
