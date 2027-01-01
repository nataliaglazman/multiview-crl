"""Stage 352 (rules: NOTES.md): stage 330's window330.py for a run that rebuilds its region. One thing is added: the trainer takes the decoder's edge from
the bank's files (192), so here it is built for the window (96), as window330.py already does for the network itself. Everything else is window330.py's.

  python regions352.py train ARM gPP CUTS BANK_2MM BANK RUN cold STEPS EVERY ... --recon-only          stage 301's warm.py (first on PYTHONPATH)
  python regions352.py export ARM gPP CUTS OUT_DIR RUN_FOLDER...                                       window330.py's own export
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "stage330"))
import window330 as W  # noqa: E402

WINDOW_SHA = "4ae52d88c660"


def fit_decoder(warm, edge):
    """ReconDecoder(units, the bank's edge) builds a decoder for `edge`."""
    decoder = warm.ReconDecoder
    warm.ReconDecoder = lambda units, _bank_edge: decoder(units, edge)


def main():
    have = hashlib.sha256(Path(W.__file__).read_bytes()).hexdigest()[:12]
    if have != WINDOW_SHA:
        raise SystemExit(f"REFUSED: window330.py is {have}, not {WINDOW_SHA}")
    if sys.argv[1] == "train":
        if "--recon-only" not in sys.argv:
            raise SystemExit("REFUSED: this wrapper trains autoencoders only")
        replace = W.replace

        def both(warm, cuts, arm, region):
            replace(warm, cuts, arm, region)
            fit_decoder(warm, warm.Bank.edge)
            print(f"decoder built for a window of {warm.Bank.edge} (stage 352)", flush=True)

        W.replace = both
    elif sys.argv[1] != "export":
        raise SystemExit("REFUSED: train or export")
    return W.main()


if __name__ == "__main__":
    sys.exit(main())
