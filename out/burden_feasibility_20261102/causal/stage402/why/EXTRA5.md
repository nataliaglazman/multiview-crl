# Larger patches on lined-up pairs (28 Dec 2026, 21:37 GMT, written before these versions ran; described only)

Seen when written: on ADNI at 2 mm, lined-up scans and patches of 2 and 4 mm in 12 mm blocks make the local task far better
posed: T1 and FLAIR agree on .57 of the answers in new people (stage 402's task: .09), and the best 512 directions hold .54 of
them (.15). In the simulation, one run of `fix_pair` (all difficulties but T1 and FLAIR lined up) with 1 and 2 voxel patches
still gained nothing and lost six-voxel signals (.89 to .50).

`big_fix_pair`: the same with patches of 3 and 6 voxels. Does the better-posed task gain anything on four- or six-voxel
signals, or at least lose nothing? This is the simulated twin of the one ADNI training I would consider.
