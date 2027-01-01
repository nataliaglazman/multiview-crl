# Stage 441, additions to RULES.md (written after RULES.md was frozen, before any code; none of the eight new networks exists yet). They fix what the rules leave open and change no line of theirs.

1. Counted on the cluster's lists before freezing (counts only): each of P, A and B holds 272 people; 0 of them are training people of their own split, 272 of 272 are training people of each other split; no person is in two groups. The three splits hold the same 982 measured people in the same order.
2. The networks: T = stage 404's set-up D (adni/stage404/exports, step 20,000), AE = stage 353's set-up C (adni/stage353/exports, step 40,000) for the paper's split; stage 438's exports for a and b. Seeds 42 and 1 in every split, so the paper's split also enters with two of its three seeds.
3. Folds: the paper's split has stage 440's (seed 391); a and b have seeds [441, 1] and [441, 2]. Trained-on teachers: seed [441, split, 1]. When the number of teachers is odd, the two groups take turns in giving one more.
4. Measures: stage 384's table (the same values as stage 440's, which the gate on its N readings checks). Head size was taken out of them with a line fitted on the paper's 710 training people; the same for every network and teacher.
5. Interval: people are drawn again within each split's own group, apart from the other splits; the same draw serves T, AE, N and S. The paper's split keeps stage 440's draws.
6. The own-part drop here compares two seeds, stage 440's compared three, so the numbers are not the same measure. The paper's split is measured again with two seeds beside. No word on them.
7. Shuffled people: read once in each split; the largest of the three counts for the gate.
8. The job is sent once all eight codes exist and stage 438's own jobs, its reading included, have ended, well or not: a failed reading there says nothing about the codes. If one of the eight training runs fails, nothing is sent and Natalia is asked.
