"""A milder made-up world, second version: the detail that the regions add is as well shared as the anatomy, and the volumes need more of it, so that the join reads about .05 more as it is (known: +.052) and the step costs little (known on ADNI: .007)."""
import tune
tune.BASE.update(ra=(.98, .85), rb=(.97, .85), cB=1.0, ny=1.3, bP=.8, oP=.5)
import fix3, sys
from joblib import Parallel, delayed
def go(*k):
    import tune
    tune.BASE.update(ra=(.98, .85), rb=(.97, .85), cB=1.0, ny=1.3, bP=.8, oP=.5)
    import fix3
    fix3.mild.__defaults__ = (tune.BASE, (42, 1), 40)
    return fix3.go(*k)
if __name__ == "__main__":
    print("volumes: shared mixed one nothing", flush=True)
    for s in Parallel(n_jobs=int(sys.argv[1]), return_as="generator_unordered")(delayed(go)("mild", s) for s in sys.argv[2:]): print(s, flush=True)
