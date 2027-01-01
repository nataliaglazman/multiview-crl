"""Stage 468: makes warm.py from stage 301's trainer (74919e5963e4) by exact replacements, each found exactly once."""
import hashlib
from pathlib import Path

H = Path(__file__).resolve().parent
s = (H.parent / "stage301/warm.py").read_text()
assert hashlib.sha256(s.encode()).hexdigest()[:12] == "74919e5963e4"


def swap(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old)
    s = s.replace(old, new)


swap("""The pilot control's recipe and objective""", """Stage 468's copy of stage 301's (74919e5963e4; rules in causal/stage468/NOTES.md); with its options off it trains as stage
301's copy does.

  --recon-weight auto   now also with --backbone ae (arm R): each scan's code rebuilds its own clean scan, beside the InfoNCE.
  --style-units N       arm S (needs --backbone ae --recon-weight auto): local468.py's style code of N numbers a scan. Each
                scan is rebuilt twice, from its own code and style and from the other scan's code with its own style; codes
                and styles are kept apart by a penalty.

The pilot control's recipe and objective""")
swap("""        or a.content_units is None or (a.recon_weight is not None and not a.recon_only) or a.gauge != "batch"
""", """        or a.content_units is None or (a.recon_weight not in (None, "auto") and not a.recon_only) or a.gauge != "batch"
""")
swap("""    p.add_argument("--vicreg", action="store_true",""", """    p.add_argument("--style-units", type=int, default=None, help="Numbers of the style code beside the content (stage 468 S)")
    p.add_argument("--vicreg", action="store_true",""")
swap("""    if a.vicreg and a.recon_only:
""", """    if a.style_units is not None and (
        a.backbone != "ae" or a.recon_weight != "auto" or a.style_units < 1 or a.shared_encoder or a.vicreg
    ):  # stage 468 S
        raise ValueError("--style-units needs --backbone ae and --recon-weight auto, without --shared-encoder or --vicreg")
    if a.vicreg and a.recon_only:
""")
swap("""            recon = nn.ModuleList(ReconDecoder(units, train.t1.shape[-1]) for _ in range(2)).to(a.device)
""", """            recon = nn.ModuleList(ReconDecoder(units + (a.style_units or 0), train.t1.shape[-1]) for _ in range(2)).to(a.device)
""")
swap("""    parameters = [q for q in model.parameters() if q.requires_grad]
    if recon is not None:
        parameters += list(recon.parameters())
""", """    style = None
    if a.style_units is not None:  # stage 468 S
        import local468

        with torch.random.fork_rng(devices=[]):  # as the decoders' init
            style = local468.Style(model, a.style_units).to(a.device)
        print("style code of", a.style_units, "numbers a scan; each scan rebuilt from its own and from the other scan's"
              " code, with its own style", flush=True)
    parameters = [q for q in model.parameters() if q.requires_grad]
    if recon is not None:
        parameters += list(recon.parameters())
    if style is not None:
        parameters += list(style.parameters())
""")
swap("""            row["heldout_recon"] = heldout_recon(model, pool, recon, test, units, a.device)
""", """            row["heldout_recon"] = heldout_recon(model, pool, recon, test, units, a.device)
        elif recon is not None and a.backbone == "ae":  # stage 468
            import local468

            row["heldout_parts"] = local468.heldout(model, pool, recon, style, test, units, a.device, recon_loss)
            print(f"step {step:5d} held-out rebuilding", row["heldout_parts"], flush=True)
""")
swap("""        "recon": recon,
    }
""", """        "recon": recon,
        "style": style,
    }
""")
swap("""            h = model._encode(x, 2, None)
            code = pool(h)
            pair = torch.stack(code[:, :units].chunk(2))
""", """            if style is not None:
                style.on = True  # stage 468: keep this pass's last features
            h = model._encode(x, 2, None)
            code = pool(h)
            pair = torch.stack(code[:, :units].chunk(2))
            if style is not None:
                style.on = False
""")
swap("""            terms["recon"] = terms_recon = sum(
                recon_loss(recon[v](code[v * b : (v + 1) * b, :units]), clean[v * b : (v + 1) * b, :1]) for v in range(2)
            ) / 2
""", """            if style is None:
                terms["recon"] = terms_recon = sum(
                    recon_loss(recon[v](code[v * b : (v + 1) * b, :units]), clean[v * b : (v + 1) * b, :1]) for v in range(2)
                ) / 2
            else:  # stage 468 S
                kept = style()
                terms["own"], terms["swap"] = style.rebuilt(recon, pair, kept, clean, recon_loss)
                terms["recon"] = terms_recon = (terms["own"] + terms["swap"]) / 2
                terms |= style.apart(pair, kept, step)
""")
swap("""                loss = loss + recon_w * terms["recon"]
""", """                if style is not None:  # stage 468 S: weighed against the InfoNCE alone, as the rebuilding is
                    loss = loss + style.weighed(terms["apart"], loss, step)
                loss = loss + recon_w * terms["recon"]
""")
swap("""                state["recon"] = {"decoders": recon.state_dict(), "weight": recon_w}
""", """                state["recon"] = {"decoders": recon.state_dict(), "weight": recon_w}
            if style is not None:
                state["style"] = style.state_dict()  # stage 468
""")
(H / "warm.py").write_text(s)
print(hashlib.sha256(s.encode()).hexdigest()[:12])
