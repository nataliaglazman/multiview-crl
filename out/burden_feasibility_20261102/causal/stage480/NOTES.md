# Stage 480: notes

- **Approved.** Natalia, 30 Dec 2026, 18:30 GMT: "Run all four", on the question "Shall I run all four: experiment 2 on the lab PC; one GPU export of at most an hour and one scoring job on the cluster for experiment 3; one processor job on the cluster for experiment 4; and for experiment 1 a processor job that checks the targets, at most ten training runs on the cluster (12 GPU hours at most), and the processor jobs that read them?". For this stage: one processor job on the cluster. The rules (`RULES.md`, checksum in `written_at.txt`) are frozen from here on.
- **30 Dec, 18:56 GMT, before the job is sent and before any real share of a repaired code was made:** programs `load480.py`, `share480.py`, `recount480.py`, `job480.sh`, frozen in `sent.sha256`. What the rules leave open: (a) the interval of question 1 draws the three pairs of runs again beside the 1,000 draws of people (stage 406's recipe, `[406, 3]`), the wider choice; the intervals of question 2 are per pair, over people only. (b) A pair's share is the ratio of the mean R2 of its two directions, as in stage 388, with the same draws for every code (`default_rng(480)`), so the first pair's saved interval (.1535 to .1830) returns only about, its value within .001.
- Rehearsed on 420 made-up people on the PC (`trial480.sh`): the whole job ends well and both programs agree; a saved share that is .02 off stops the job before anything is read; so does a changed file.

## Result (30 Dec, job ended 19:06 GMT; `back/result.txt`, `back/result.json`)

All checks pass: stage 388's shares come back (.169, .187, .181 for the usual 1 mm code; .096, .099, .104 for the tuned autoencoder); the second region run predicts .229, .229, .224 of the regions' own parts; with people shuffled at most -.003. The second program agrees (largest distance 1.3e-14, every word).

Share of what a region shows by itself in both scans that a whole-brain code reaches (three pairs of runs):

| code | share | minus the usual code of that resolution | words |
|---|---|---|---|
| usual, 1 mm | .179 [.162, .194] | | |
| **RC, 1 mm** | .247 [.234, .260] | +.068 [+.054, +.081] (+.074 +.055 +.075) | **RAISES IT; STILL LACKS MUCH** |
| usual, 2 mm | .150 [.134, .164] | | |
| **LD, 2 mm** | .248 [.236, .260] | +.098 [+.085, +.113] (+.093 +.094 +.107) | **RAISES IT; STILL LACKS MUCH** |
| RC, 2 mm (described) | .250 [.237, .264] | +.100 [+.089, +.113] | raises it; still lacks much |
| LD after NP (described) | .245 [.233, .258] | +.095 [+.082, +.111] | raises it; still lacks much |
| autoencoder + LD (described) | .245 [.234, .256] | +.095 [+.081, +.112] | raises it; still lacks much |
| LD's own numbers, no network (described) | .225 [.216, .236] | +.075 [+.060, +.096] | raises it; still lacks much |
| tuned autoencoder | .100 [.092, .108] | | |
| second region run in a bent form (control) | .544 [.531, .560] | | |

- **What it says:** the repair also helps in the test that has nothing to do with LD's targets, and about three quarters of what a region holds by itself stays missing. A form that is only harder to read does not explain it: the bent control keeps .54.
- **What it does not say:** that the gain is contrastive learning's own. The same task in the autoencoder gives as much (.245), and LD's own numbers, without any network, give .225. LD and RC gain alike at 2 mm (.248, .250), so this test does not tell the two apart (plain explanation 4).
- Expected: LD raises it (75%) and RC raises it (55%): both came out. Both still lack much: expected at 50% and 70%.
- **For the paper (proposed wording, not put in):** Section 6.1, after the first test: "The second test, which does not involve the targets of LD, agrees: the share of region-specific shared variation rises from 0.15 to 0.25 (difference 0.098 [0.085, 0.113]), although most of it remains missing. RC raises it similarly (from 0.18 to 0.25 at 1 mm)." Section 4 keeps "about one sixth (0.17 to 0.19)", which is the 1 mm code; at 2 mm it is .15.
