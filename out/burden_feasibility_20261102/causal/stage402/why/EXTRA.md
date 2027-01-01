# Extra simulated versions (28 Dec 2026, chosen after seeing sim402.py's first results; described, never used by a rule)

Same scans, six runs, networks and reader as sim402.py. One change at a time from its base, unless said.

- **How much misalignment is too much?** `pair08`: T1-FLAIR offsets half as large (median .8 voxel). `people1`, `people2`:
  people displaced by up to 1 or 2 voxels an axis instead of 3.
- **What in "passes" matters?** `steps`: 20,000 steps with all 2,000 people. `fewer`: 1,121 people with 1,500 steps.
- **Is the damage from too little room?** With the 40 extra signals: `crowded24`, `crowded48` give both methods 24 or 48
  numbers instead of 12. `base48`: 48 numbers without extra signals.
- **Is it the weight?** `crowded_w1`, `crowded_w025`: the local loss weighted 1 or .25 instead of 4.
- **Would separate numbers protect broad anatomy?** `crowded_split`, `base_split`: 24 numbers, the usual loss on the first 12
  and the local loss on the other 12. Compared with ordinary contrastive on all 24.
