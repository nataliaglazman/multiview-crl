# Details fixed before the ADNI checks ran (28 Dec 2026, 21:14 GMT)

RULES.md leaves these open. Settled after the rehearsal on made-up scans, before any ADNI number was seen. The simulation
was running and partly seen.

- Agreement between scans (reason 1) is the mean of the 1 mm and 2 mm patches' values.
- 1a: people ranked by stage 224's mean offset over the brain, cut in three. Places chosen on the middle third.
- 1b: patches of 2 mm in blocks of 6 mm, the task's own second size. Places chosen on training people in each bank.
- Reason 2 is the mean of the two scans.
- Reason 3, "add to plain's code": 512 best directions of the answers beside plain's code in the study reader, and the two
  readings' predictions combined (weights fitted on training people), against the same with a second plain code. Counts if
  either way passes.
- Reason 4: 40 look-alike batches per group (one person and the 31 nearest by the code, as in training), every place counted
  by its chance of being drawn, scans unmoved. Five random sets of 431 training people. Moved scans described.
- Reason 6: the 13,824 numbers entering the last layer, as their training principal components, turned at random because the
  reader scales each column. The answers are treated the same way.
- Described only: agreement of 3, 6 and 12 mm patches and what they say about the 253 measures; gradients at step 0; how much
  of each code the other predicts.
