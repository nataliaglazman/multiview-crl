# Test 1: do region codes add to FreeSurfer's measures?

The rules are in `RULES.md`. This folder turns them into code. Before it was put on the cluster, it had only seen made-up people.

## Files

- `region_adds.py`: the test. Commands: `checks`, `score`, `rules`.
- `load_real.py`: writes the input files on the cluster. People, cognition and markers come from stage 322's own code.
- `codes.json`: the nine saved code files, each with its checksum. All nine were on the cluster on 26 December 2026.
- `job.sh`: the cluster job.
- `submit.sh` and `wait.sh`: submit the job from the lab PC, and bring the group results back.
- `chain.sh`: waits for the checks on the lab PC, writes the counts into `NOTES.md`, and submits the scoring step if the checks passed and nothing looks odd.
- `NOTES.md`: what was asked, approved, counted and found.
- `made_up.py`: made-up people in the same file format, and the trial table.
- `test_region_adds.py`: 30 tests.
- `trial.txt`: what the script gave on made-up studies.

## Order

1. Claim a stage number and put this folder on the lab PC as `causal/stageNNN`.
2. `bash submit.sh checks` looks whether every input and every shared script is there. It changes nothing.
3. `bash submit.sh checks go` submits one CPU job. The job counts the people at each step, writes the input files and runs checks 1 to 3. It uses real people and codes, but no real score. Check 3 passes if a planted extra of 10% is found in at least 160 of 200 made-up studies. The output also names the smallest size that is found that often, which the paper states.
4. `bash submit.sh score go` submits the second job. It reads the real scores and gives the verdicts.

Steps 3 and 4 each need their own go-ahead (both were given on 26 December 2026). Step 4 is refused if a check failed, or if the script or its input changed after the checks.

## What stays where

Everything per person stays in `adni/stageNNN/data` on the cluster. Only counts, chances and shares come back, and a file that seems to hold a subject ID is not copied.

## Not tested yet

- The loader has not opened a real table or a real code. It has read stage 322's own made-up cluster folder, with the real code of stages 320 and 322 underneath. It has also placed the 16 regions with stage 330's real code and map. The columns it needs are in the real tables.
- It stops if its counts differ from those of stages 320 and 322: 1,552 people with a code, 1,129 with age, sex, APOE4 and both scans on one visit, 1,000 of them with all ten scores, 701 in stage 320, and the number of people for each marker. It also stops if it does not find 253 FreeSurfer measures, or if one of stage 320's people lacks the whole table.
