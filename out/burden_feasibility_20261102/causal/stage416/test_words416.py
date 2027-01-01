"""Stage 416: the words of RULES.md on made-up numbers, without the reader.   python test_words416.py   (reads word() and the last lines out of read416.py)"""
import ast
import json
from pathlib import Path

tree = ast.parse((Path(__file__).resolve().parent / "read416.py").read_text())
keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "word" or isinstance(n, ast.Assign) and any(getattr(t, "id", getattr(getattr(t, "elts", [None])[0], "id", "")) == "LINE" for t in n.targets)]
space = {}
exec(compile(ast.Module(keep, []), "read416.py", "exec"), space)
word, H, N, C = space["word"], "LONGER HELPS", "no gain worth having", "can't tell"
cases = [((.012, .001, .02), .005, H), ((.010, .001, .02), .005, H), ((.0099, .001, .02), .005, C), ((.012, -.001, .02), .005, C), ((.012, .001, .02), .013, C), ((.012, .001, .02), .012, C), ((.001, -.005, .009), 0., N), ((-.02, -.03, -.01), 0., N), ((.001, -.005, .010), 0., C)]
wrong = [c for c in cases if word(c[0], c[1], H) != c[2]]
print("WORDS 416", "FAILS " + json.dumps(wrong) if wrong else f"PASSES ({len(cases)} cases)")
