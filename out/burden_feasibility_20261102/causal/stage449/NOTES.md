# Stage 449: does adjusting for a late scan hide a real effect on ADNI, and what does forgetting the change cost? (tables only)

Rules: RULES.md (frozen 29 Dec 2026, 19:24 GMT), details and one corrected check: RULES_ADD.md. On this PC, no job, no training, nothing committed. No network plays a part: the reader works on FreeSurfer's 253 measures.

**Verdict by the rules (1,336 people, median gap 2.10 years): THE PROBLEM IS REAL; FORGETTING COSTS TOO MUCH.**
As it is: 60% [55, 63] of the true change (.672) kept, confounding left -4% [-14, 3]. Four directions out: 92% [90, 95] kept, 39% [33, 45] left; +33 points [30, 36] kept for +44 points [40, 48] more confounding.

Whole table: closed/result.txt. Everything but the first table is described only.
Checks: self-test; 253 measures of the paper's 982 people within 1.6e-10 SD (the check first failed at .68 because its own head-size line was wrong: stopped.txt); second program (2,000 drawn studies) within .002.
Files: load449.py (load449_before_fix.py = before the check was corrected), late_scan.py, second449.py, checks.txt, checks2.txt, second.txt.
