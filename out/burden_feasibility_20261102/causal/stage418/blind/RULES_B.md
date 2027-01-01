# Stage 418: a check without labels. Does a scan's own local detail add to its code when the OTHER scan is to be read?

Written 29 Dec 2026, about 04:10 GMT, before anything of it was computed; asked for by the project's coordinator (relays of 03:58 and 03:59 GMT). Processor only, nothing trained, no FreeSurfer measure used. It answers the objection that the FreeSurfer measures need not be ADNI's true factors.

**Reason.** If a T1 code held all the shared content that a list of measured FLAIR numbers shows, nothing else worked out from the same T1 scan could help to say those numbers. Style can't raise a false alarm: T1's style says nothing about FLAIR.

**People.** The 431 people with both 2 mm scans whom none of these networks was trained on. All averages, spreads and patterns come from the 1,121 training people, scans not moved.
**t:** the 256 loudest local-detail patterns of a scan (attempt L's). As something to be read, each at spread 1; as something to read with, at the numbers' own sizes, like the study's other sets of patterns. **z:** a scan's code, 512 numbers.
**Reading.** From T1 to FLAIR, FLAIR's 256 numbers from (i) T1's code, (ii) T1's code with T1's own t, (iii) T1's own t alone; then from FLAIR to T1. The study's reader W (straight line, then kernels; penalties by leave-one-out), five random parts of the 431 (seed 418), scaling and settings inside the parts. Mean R2 over the 256. **Gap = (ii) - (i).** Intervals: 1,000 draws of people, the same for every set.
**Main version: scanners out.** From codes and numbers, first the average of the scan type's own protocol, then the average of the site, is taken out; averages from the training people, pulled towards zero with n/(n + 5). "As it is": described.

**Safety first; if one fails, the answer is CAN'T TELL and stops there** (main version, each direction). It fails if another person's t in place of the own RAISES R2 by .005 or more (usual code or L2, mean of three seeds); or with the scan's 512 local-detail numbers as the "code" the gap is +.005 or more. Both are one-sided (coordinator's correction of 04:02 GMT, taken in before anything was computed or frozen): numbers that say nothing cost a little, and a loss only works against finding a gap. The cost of another person's t is given beside each gap, described only.

**Ruled (main version)**
- **R1. THE USUAL CONTRASTIVE CODE LACKS SHARED CONTENT** if its gap, the mean of seeds 42, 1, 2, is .02 or more with the whole interval above 0, in both directions.
- **R2. THE SECOND TASK BRINGS IT BACK** if, over both directions and three seeds, L2's gap is at most half of the usual code's AND L2's code alone says the other scan's numbers better than the usual code by .02 or more with the whole interval above 0.
- The same two lines of R2 for attempts 24 and 25 when their networks have ended, seed 42 against the usual code of seed 42, as their own verdicts.

**Described:** the autoencoder; small matches (stage 415) and small matches of the own scan (stage 420); L5 (the task without the match); plain patterns as the task; the autoencoder with the task; the paper's 1 mm whole-brain code; the 16 regions' code; the loudest 10 numbers, 11 to 50, the rest; as it is.

**Known when this was written.** A straight line from one scan's t to the other's guesses the 272 measured new people at R2 .28 and .29 (part of these 431). The coordinator's made-up brains: usual code .072 to .085 with own detail and .084 to .095 back; L2's recipe .102 to .096 and .095 to .095. L2 was trained to say its own scan's t: that its code holds t is its aim, and R2 asks whether it holds the part that the other scan shows too.

**Limits.** Local detail shows one kind of content; a gap of 0 does not mean that nothing is missing. "Lacks" means: not readable by this reader from 345 people; the reader pays for wide sets, which works against (ii). A cause that both scans share but that is no anatomy (the site, movement) would count as shared content; the site's average is taken out, movement is not. The 431 have been read many times in this study, though not with this question.
