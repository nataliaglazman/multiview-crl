# Stage 414: the way without a deep network, on simulated brains nobody has seen. Rules

From the brief of the project's assistant (28 Dec 2026), with how I carry it out. Processor only. Written before any code of this stage ran on the new people. Before that, only stage 302's old scans were used (old.json) and white-matter maps of stage 302's old people (places.json).

**Why.** Stage 398's addendum found, step by step and on the same 1,000 new people of stage 302, a way that holds the faint spot without a deep network: take out of every scan what its 128 loudest whole-brain patterns predict with a curve, then keep the 2 loudest patterns of what is left in each of 75 small windows. The number 128 and the 2 loudest patterns were chosen after looking at those people. So the way needs a test on new people, new draws of the generator and other places.

**Three new sets** (made414.py): stage 302's generator, graph, spot (same strength, .40, radius .06) and scan settings; only the seed of the people changes (4141000, 4142000, 4143000, never used; the old one is 42). Each 1,121 training people and 1,000 new people. With the old seed the builder gives stage 302's scans byte for byte (24 people).

**Places.** Set 1: the old place, voxel [35, 38, 38]. Sets 2 and 3: two other places, drawn from a fixed seed (414) before any reading: **[39, 28, 39] and [27, 27, 26]**. The generator puts the spot at the voxel with room (white matter, clear of the lesion) that lies nearest the wanted voxel. So I drew from the 475 voxels where each of stage 302's 3,400 people has room within 2 voxels along each axis, at least 10 voxels from the old place, from the lesion's place and from each other. In a new person the spot may land a little further off; how far is in made.json. If a person has no room anywhere the build stops, and I tell the assistant.

**Recipe, fixed** (stage 398's over398.py, unchanged). For each scan type apart, learned on the set's 1,121 training people only: the 128 loudest whole-brain patterns; from them a curved prediction of the whole scan (kernel ridge, width and penalty by the left-out error, training people predicted by fits without them); the difference; in the same 75 windows (16 voxels a side) its 2 loudest patterns.

**Reader** as before: over398.one, that is stage 326's reader in five folds of the 1,000 new people (800 fit, 200 read, in turn). Own part, T1 and FLAIR apart.

**1. Main question.** Does the spot's own part read R2 .40 or more from T1 and from FLAIR? **HOLDS: in all three sets. IN PART: in two. NO: fewer.**
**2. Second question, same line and words:** the 2 best matched T1-FLAIR pairs of patterns a window in place of the 2 loudest.

**Described, no line:** all eight factors; the 278 loudest whole-brain patterns (as many numbers as the 128 and the 150 of the windows together); the windows without taking anything out; the 128 patterns alone, and beside the recipe's numbers; stage 302's labelled reader on the whole scan (called the ceiling; it is a straight-line reader, so a curved reader of few numbers can lie above it: on the old scans T1 .57, recipe .67); a curved reader fitted on the 1,121 training people and read in the 1,000 new ones.

**Checks; if one fails, nothing is read and I tell the assistant.**
- On stage 302's scans, the three draws of 1,121 people of point 8, the program gives the old readings again (to within 1e-4): spot .67/.63, .65/.63, .63/.59.
- Each new set: 1,121 and 1,000 people, all numbers finite, nobody twice across sets or with stage 302's people.
- Each new set, each scan type: the spot's strength (the first 100 training people drawn with and without it; root of the summed squared difference, mean over people) is within 15% of that in stage 302's first 100 training people.
- Ceiling: in set 1 (the old place) within .10 of the mean over the three old draws. In sets 2 and 3 the spot moves more from person to person, which can make it harder for a straight-line reader without any fault of the set. There the ceiling only has to be .40 or more; it is given beside the answer.

**Limits, said with the answer.** Simulated brains only; the generator, the spot's strength and the numbers 128, 75 and 2 come from stage 302 and 398; the spot stays at one place in all people of a set.
