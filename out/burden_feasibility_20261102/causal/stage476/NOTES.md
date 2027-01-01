# Stage 476: a less hand-set fine-detail task (the T1-FLAIR pairs decide what the code must keep)

Rules: `RULES.md` (frozen 30 Dec 2026, 18:07 GMT, see `frozen_at.txt`; programs in `frozen.sha256`). By the Claude session of stages 467 and 469, second account.
**Status: check sent 30 Dec 2026, 18:07 GMT (`burden-s476-check`); no result yet.**

## Files
| file | what it does |
|---|---|
| `pairs476.py` | how the pairs choose (regularised canonical correlation; penalty and strengths from people left out), and the versions of the numbers that run on the card (random filters, the first network's inner layer) |
| `check476.py` | the check (make, inner, codes, reads, count, protocol, rule) and the scoring of the one network (netrule) |
| `run476.py` | the training: attempt 25's, byte for byte (`warm.py`, `local415.py`, `aim418.py`, `fly418.py`), with other numbers to say |
| `job_check476.sh`, `job_train476.sh`, `go476.sh` | cluster jobs, and the script that sends one job once and brings back group results. The training refuses to start unless `rule.txt` says TRAIN F or TRAIN I |
| `test476.py`, `test_words476.py`, `trial476.sh` | the tests below |
| `back/` | group results from the cluster |

Files with one row a person stay in `adni/stage476/` on the cluster. On the lab PC: `/data/natalia/stage476/local` (five networks' codes, remade for a test) and `/data/natalia/stage476_trial` (made-up scans only); both are this stage's own.

## Tests before anything was sent
- `test476.py`, 13 of 13: the pairs are those of a direct calculation (gap 2e-15); pairs mixed up on purpose share nothing (.45 against 22); the card's random filters are scipy's (gap under .01 of a spread); the card's inner layer is the network's; nothing of it is trained or saved.
- `test_words476.py`, 18 of 18: the rule's words on 13 made-up outcomes; the shared count gives stage 474's saved values on five networks to the second decimal (attempt 25 101.19, plain 83.73 and 83.58, small matches 71.98, own detail 99.03). Its intervals are about 3 either way.
- `trial476.sh`: the job scripts themselves on made-up scans of 32 voxels: a first network, the check, a refusal to train without the check's word, both kinds of training, both scorings.

**Found and mended before freezing:**
- numpy's quick routine for the pairs gave up on some matrices (the maths library's fault, also with one thread). The pairs now go through the symmetric product.
- With very few people in a fold, a resample can leave no spread: the interval of the shared count was not a number, and the rule would have read that as "does not pass". Such a correlation now counts as 0, and the rule stops at any value that is not finite. It cannot happen with the 272 (about 54 a fold).

**Not rehearsed:** the protocol reading (`local418.scanner`, used as it is; the made-up people have no scanner table).
