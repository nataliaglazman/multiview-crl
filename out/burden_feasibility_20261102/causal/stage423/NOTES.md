# Stage 423: lined-up scans at 2 mm

Rules: `RULES.md` (frozen: `frozen_at.txt`, `frozen.sha256`). Claimed 29 Dec 2026 06:14 GMT.

- 06:15 to 06:37 GMT: the set `bank_n4_96_aligned` built and checked on the cluster (`back/bank.json`, `back/agree.json`); all gates hold.
- 06:17 to 06:22: training job rehearsed on made-up scans (`trial.log`): the partner's first steps repeat; killed and continued = unbroken; too little time, a changed loss, setting or program each refused.
- 06:17 to 06:19: the comparison rehearsed with stage 415's saved codes in place of the new ones: its published lead over one match comes out again (+.045, .311 against .266), stage 415's readings exactly (gate R2 0), and the second program agrees.
- 06:38 GMT rules frozen; 06:38:38 to 06:38:52 the three networks submitted; watcher `go_train423.sh` on the PC.

## Result (29 Dec 07:58 GMT)

**CAN'T TELL.** All gates pass (first steps repeat in every printed digit, 3 of 3; T1 codes equal whichever set is read; stage 415's readings and stage 406's bias come out again; the second program agrees). 8,402 s of graphics card (2.3 of 3 hours).

| 253 measures, new people | lined up | current | difference |
|---|---|---|---|
| both scans (the question) | .268 | .266 | +.0020 [-.0032, +.0066]; pairs +.0017, +.0026, +.0016; line .014 |
| T1 alone | .270 | .269 | +.0006 [-.0043, +.0055] |
| FLAIR alone | .259 | .253 | +.0059 [+.0004, +.0120]; pairs +.0090, +.0049, +.0039 |
| small structures | .204 | .201 | +.0024 [-.0013, +.0063] |
| large structures | .332 | .331 | +.0015 [-.0068, +.0086] |
| medial temporal own parts | .071 | .071 | -.0002 [-.0064, +.0057] |
| bias left, usual adjustment | .481 | .482 | .0003 less [-.0013, +.0019] |

- Cross-reading, both scans: old network on lined-up scans +.0024 [-.0001, +.0048]; training on them, read lined up, -.0004 [-.0048, +.0038]; read on current +.0013. So nothing points to training as the source of the little there is.
- The interval stays below the line and the three pairs agree closely, so a gain of .014 looks unlikely here. That is a description: the rule has no word for "no gain". Training luck was not needed to explain anything.
- FLAIR alone is one of many described numbers: a lead, no finding.
- Held-out matching loss on each set's own scans is a little lower on the lined-up set throughout (.033 against .038 to .041 at the end).
- Limit: random moves separate for the two scans; whether the same move for both would let lining up count is untested.
