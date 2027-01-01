"""score338.py on made-up people and measures (trial of job_s338.sh on the PC only)."""
import sys

if sys.argv[1] == "read":
    import trial336  # noqa: F401  (stage 336's stand-ins: 300 training people, 190 with measures, 90 new)

import pairs as P
import score338 as S

P.SIZES = (0, 25, 50, 100, 200, 300)
P.one_run.__defaults__ = (P.SIZES, 5, True)
P.read.__defaults__ = (P.SIZES,)
S.FIT_PEOPLE = (190, 90)
if __name__ == "__main__":
    S.main()
