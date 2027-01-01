# Stage 430: results (29 Dec 2026, 19:32 GMT; rules counted again, agree)

- Rule 1, do smaller boxes help? **THEY DON'T**: 1,024 minus 256 boxes -.017 [-.033, -.005], 0 of 3.
- Rule 2, does the code keep more, the finer the question? **CAN'T TELL**: 64 boxes minus one match +.042 [.035, .051]; 256 minus 64 +.003 [-.004, .011].
- Rule 3, does taking out what all boxes share help? **IT DOESN'T**: -.011 [-.019, -.003], 0 of 3.
- Mean R2: one match .266, 64 boxes .307, 256 .311, 1,024 .294, every 8 mm cell .291, shared part out .300; autoencoder .247, with small matches .301.
- Bias left, gentler (described): .427, .392, .388, .402, .405, .397; .431, .382.
- Not tested: why smaller boxes do worse (T1 and FLAIR are shifted apart by up to 3 mm, named beforehand as a suspect).
- Tables: `../stage428/after/`.
