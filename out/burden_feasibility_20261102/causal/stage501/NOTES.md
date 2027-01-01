# Stage 501: notes

Rules: `RULES.md`. The question: between two scans of one person, is the new network steadier than the formula it is asked with?

**Status, 31 Dec 2026, 21:10 GMT: READ.** Frozen at 20:47, run 20:47 to 20:55, second program done by 21:10 (largest distance 1.6e-08, the same words: RECOUNT AGREES), frozen files unchanged. Before the freeze no number of the formula on a repeat scan, or on a scan of changed contrast, existed. Both programs refused to make one.

## Result: THE FORMULA IS AS STEADY

How far two scans of one person lie apart (0: the same numbers, 1: as far as two different people):

| | usual network (one copy) | new network, its answers (three copies) | the formula | network minus formula | word |
|---|---|---|---|---|---|
| another scanner (20 volunteers) | .155 | .097 | .090 | +.0066 [.0042, .0089], line .010 | AS STEADY |
| strong movement (147) | .235 | .132 | .132 | +.0007 [-.0034, .0043], line .014 | AS STEADY |
| another visit, same scanner (9, described) | .040 | .040 | .039 | +.0013 [-.0007, .0027] | AS STEADY |
| slight movement (141, described) | .134 | .083 | .081 | +.0016 [-.0003, .0035] | AS STEADY |

- **What it means:** nothing measured so far needs the trained whole-brain network: agreement, reading, four other studies, graphs and now repeat scans come out alike. The formula is the simpler method.
- **For another scanner the formula is a little steadier,** in every copy; the difference is certain but smaller than the line fixed beforehand (stage 486's own word would be HIGHER).
- **Both are much steadier than the usual network** (one copy of it; for another scanner .097 and .090 against .155, for strong movement .132 and .132 against .235). For the formula this is described, no rule was fixed for it.
- **Where they differ:** in the faintest shared patterns (numbers 151 to 292: .243 against .214 for another scanner, .327 against .268 for strong movement), which carry 3% of the variance between people. The same numbers move in both (rank correlation .94 and .85).
- The answers miss more of the formula's numbers in the volunteers' scans (.185, .170) than in ADNI (.136, .126).
- **My expectation was wrong:** I gave the network being steadier 50% and 45%, and this outcome 10%. Training on shifted and turned scans did not make its answers steadier than the numbers it was asked for.

## To do (done)

1. In `RULES.md`, put what you expect in place of the line "(blank: to be filled in before freezing)".
2. `bash go501.sh freeze`
3. `nohup bash go501.sh run > /dev/null 2>&1 &` (5 processes at nice 10; about 6 minutes for the run and 8 for the second program on a free PC, twice that when others use it). It writes `steady.txt`, `steady.json` and `recount.txt`. The result counts if `recount.txt` ends with RECOUNT AGREES.

## Files

| file | what |
|---|---|
| `steady501.py` | gates and run; scans, groups, measures and intervals are the functions of `stage484/analysis484.py`, `stage484/repeat484.py` and `stage486/rescan486.py`, imported as they are |
| `recount501.py` | everything a second time from the text of the rules: own list of scans, own network pass, own formula (numpy, scipy), own intervals and words |
| `test501.py`, `test.log` | 30 tests on made-up numbers, planted faults included: all pass |
| `trial501.py`, `trial.log` | the whole path (refusal, freeze, run, second program) on made-up scans, networks and a made-up formula: passes, the two programs 3e-7 apart |
| `gates.json`, `gate.log` | gates 1 to 3, how far the network's three copies move, and the words where the answer is known |
| `/data/natalia/stage501/asked_B.npz` | the formula, 720 MB, private folder; sha256 `61a9b4c1...a1048`, the same on the cluster |

## What was looked at before the freeze

- What the formula's file holds, before it was copied: for each scan type the brain's places, 12 filters, average, spread and middle of the raw numbers, and the sums (about 300,000 x 292); one check word. No row a person.
- The formula on ADNI's own scans only, for its agreement and reading (gate 2) and for what the network misses of it (gate 3). On eight of these scans the second program's formula gives the same numbers (3e-6 of their spread).
- The three copies of the network and the usual one on the repeat scans. That is where the lines come from.
- The second program's own network pass, scans and groups on the real repeat scans, networks only: the three copies and their codes come out as in `gates.json` (2e-9 apart).
