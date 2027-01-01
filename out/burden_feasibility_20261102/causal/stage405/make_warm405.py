"""Makes stage 405's trainer copy (warm.py here) from stage 313's (dce3bcec9fd4, itself stage 276's with two repairs for --recon-only), and export405.py from stage 276's export276.py. Every change is an
exact replacement that must match once. Rules: causal/stage405/RULES.md. One new option, off by default:

  --fine-last   with --fifth-conv: the fifth convolution keeps the fourth's grid and gives 8 channels (64 -> 8, kernel 3, stride 1, padding 1, GELU) in place of halving it at 64 channels. At 1 mm that is
                12^3 x 8 = 13,824 numbers before the linear map, as many as 6^3 x 64.

  python causal/stage405/make_warm405.py
"""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE, SOURCE_SHA = HERE.parent / "stage313" / "warm.py", "dce3bcec9fd4"
EXPORT, EXPORT_SHA = HERE.parent / "stage276" / "export276.py", "1e1537ea7743"

EDITS = [
    (
        '''Stage 313's copy of stage 276's (7722db0a2a5e; rules in causal/stage313/NOTES.md) adds two things for --recon-only,
''',
        '''Stage 405's copy of stage 313's (dce3bcec9fd4; rules in causal/stage405/RULES.md) adds one option, and with it off it trains exactly as
stage 313's copy does (check_copy405.py compares them):

  --fine-last   with --fifth-conv: the fifth convolution keeps the fourth's grid and gives 8 channels (64 -> 8, kernel 3, stride 1,
                padding 1, GELU), so the map is (edge / 16)^3 cells of 8 channels (12^3 x 8 at 1 mm, as many numbers as 6^3 x 64).

Stage 313's copy of stage 276's (7722db0a2a5e; rules in causal/stage313/NOTES.md) adds two things for --recon-only,
''',
    ),
    ("    def __init__(self, channels, edge, units, five=False):\n        super().__init__()\n        depth = 32 if five else 16\n",
     "    def __init__(self, channels, edge, units, five=False, fine=False):\n        super().__init__()\n        depth = 32 if five and not fine else 16\n"),
    (
        """        if five:  # stage 276 --fifth-conv: E512's fourth convolution repeated
            layers += [nn.Conv3d(64, 64, 4, stride=2, padding=1), nn.GELU()]
        self.net = nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * cells**3, units))
""",
        """        if five and not fine:  # stage 276 --fifth-conv: E512's fourth convolution repeated
            layers += [nn.Conv3d(64, 64, 4, stride=2, padding=1), nn.GELU()]
        if fine:  # stage 405 --fine-last: the fifth convolution keeps the grid and gives 8 channels
            layers += [nn.Conv3d(64, 8, 3, stride=1, padding=1), nn.GELU()]
        self.net = nn.Sequential(*layers, nn.Flatten(), nn.Linear((8 if fine else 64) * cells**3, units))
""",
    ),
    ("def ae_arm(model, model_seed, channels, edge, units, five=False):\n", "def ae_arm(model, model_seed, channels, edge, units, five=False, fine=False):\n"),
    ("        model.encoder = FlatEncoder(channels, edge, units, five)\n", "        model.encoder = FlatEncoder(channels, edge, units, five, fine)\n"),
    ("""int(a["content_units"]), a.get("fifth_conv") == "True")\n""", """int(a["content_units"]), a.get("fifth_conv") == "True",\n                  a.get("fine_last") == "True")\n"""),
    (
        """        "--fifth-conv", action="store_true", help="With --backbone ae: E512's fourth convolution repeated (stage 276)"
    )
""",
        """        "--fifth-conv", action="store_true", help="With --backbone ae: E512's fourth convolution repeated (stage 276)"
    )
    p.add_argument(
        "--fine-last", action="store_true", help="With --fifth-conv: the fifth convolution keeps the grid, 8 channels (stage 405)"
    )
""",
    ),
    (
        """    if (a.fifth_conv or a.resume) and a.backbone != "ae":  # stage 276
""",
        """    if a.fine_last and not a.fifth_conv:  # stage 405
        raise ValueError("--fine-last needs --fifth-conv")
    if (a.fifth_conv or a.resume) and a.backbone != "ae":  # stage 276
""",
    ),
    (
        """            model, args.model_seed, 2 if a.residual or a.cut_residual else 1, edge, units, a.fifth_conv
        ).to(a.device)
        if a.fifth_conv:  # stage 276
""",
        """            model, args.model_seed, 2 if a.residual or a.cut_residual else 1, edge, units, a.fifth_conv, a.fine_last
        ).to(a.device)
        if a.fine_last:  # stage 405
            print(f"fine last layer: the map is {edge // 16}^3 cells of 8 channels", flush=True)
        elif a.fifth_conv:  # stage 276
""",
    ),
]
EXPORT_EDITS = [
    ('"""Stage 276\'s export (rules in causal/stage276/NOTES.md):', '"""Stage 405\'s copy of stage 276\'s export276.py (1e1537ea7743), written by make_warm405.py: it must be run from this folder so that warm is stage 405\'s copy,\nwhose load_ae_run also builds the finer last layer when the run\'s report says --fine-last.\n\nStage 276\'s export (rules in causal/stage276/NOTES.md):'),
    ('    if not warm.__file__.endswith("/stage276/warm.py"):\n        raise SystemExit(f"warm is {warm.__file__}, not stage 276\'s copy")\n',
     '    if not warm.__file__.endswith("/stage405/warm.py"):\n        raise SystemExit(f"warm is {warm.__file__}, not stage 405\'s copy")\n'),
    ('raise SystemExit(f"code_audit imports {code_audit.warm.__file__}, not stage 276\'s copy")', 'raise SystemExit(f"code_audit imports {code_audit.warm.__file__}, not stage 405\'s copy")'),
    ('          "with the fifth convolution" if args.get("fifth_conv") == "True" else "", flush=True)', '          "with the fifth convolution" if args.get("fifth_conv") == "True" else "", "as the finer last layer" if args.get("fine_last") == "True" else "", flush=True)'),
]


def main():
    for source, want, edits, out in ((SOURCE, SOURCE_SHA, EDITS, "warm.py"), (EXPORT, EXPORT_SHA, EXPORT_EDITS, "export405.py")):
        text = source.read_text()
        if hashlib.sha256(text.encode()).hexdigest()[:12] != want:
            raise SystemExit(f"{source} is not {want}")
        for k, (old, new) in enumerate(edits, 1):
            if text.count(old) != 1:
                raise SystemExit(f"{out}: edit {k} matches {text.count(old)} times")
            text = text.replace(old, new)
        (HERE / out).write_text(text)
        print("wrote", HERE / out, hashlib.sha256(text.encode()).hexdigest()[:12], len(edits), "edits")


if __name__ == "__main__":
    main()
