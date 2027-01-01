# Stage 482, amendment: the test runs on the lab PC

Written 31 Dec 2026, before any number of this stage was made. `RULES.md` and all programs stay as frozen at 09:42:53 GMT.

**Why.** Since 09:37 GMT the cluster takes jobs but starts none of ours. `burden-s482-graph`, sent at 09:46:57, never got a pod.

**The user's words.** "can we run this on the pc isntead". I listed what would be copied (the networks' codes, blood markers, tau PET, APOE4, age, sex and cognition scores, one row a person, about 1.1 GB) and asked: "Is it OK to copy these per-person ADNI files from the cluster to this PC for this one test, and delete them when it's done?" Answer: **"yes"**. This holds for this test only. The rule that such files stay on the cluster is unchanged for everything else.

**What changes**

1. The job runs here, on 16 processors that others use too, so with 7 workers a chain instead of 14. That changes no number.
2. Copied: only files that a traced rehearsal opened, and the older stages' pieces that the programs link to. They lie in a private folder in memory (`/dev/shm/stage482_private`, readable by this account only; the PC has no swap space, so nothing reaches the disk). Every copy is compared with the cluster's checksum.
3. Files that stages 433 and 434 checked but this test never opens are not copied. Their checksums are checked on the cluster. That is the only change in the job (`job482pc.sh` against `job482.sh`).
4. Gate 5 now reads: no subject ID in anything that is kept. Kept: group numbers and logs. Everything else is deleted at the end.
5. Another processor and other versions of the libraries. Gate 2 (old numbers made again within 1e-6) is the check that this does not matter. If only that limit fails, by rounding, the size of the difference is reported and nothing is read until it is explained.
