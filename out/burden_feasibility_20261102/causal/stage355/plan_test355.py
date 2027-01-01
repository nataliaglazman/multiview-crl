"""Stage 355: the pilot's order and pick against the rules, case by case."""
import next355 as P

plan, pick = P.plan, P.pick
assert plan([], {}) == ([], [])
assert plan([4, 8, 16, 32], {})[0] == ["con_32", "ae_32"]
assert plan([4, 8, 16, 32], {"ae_32": 0.1})[0] == ["con_32", "ae_32"]
assert plan([4, 8, 16, 32], {"con_32": 0.2999}) == (["con_32", "ae_32", "con_32x4", "ae_32x4"], [])
want, strengths = plan([4, 8, 16, 32], {"con_32": 0.30})
assert want == ["con_32", "ae_32", "con_16", "ae_16", "con_8", "ae_8", "con_4", "ae_4"] and strengths == [4, 8, 16, 32] and len(want) == 8
assert plan([16], {"con_16": 0.5}) == (["con_16", "ae_16"], [16])
low = {"con_4": 0.29, "ae_4": 0.0, "con_8": 0.40, "ae_8": 0.25, "con_16": 0.60, "ae_16": 0.30, "con_32": 0.80, "ae_32": 0.75}
assert pick([4, 8, 16, 32], low)[0] == 16  # 4 has a gap of .29 but contrastive reads under .30
assert pick([8, 32], low)[0] == 8 and pick([32], low)[0] is None
print("PLAN TEST PASSES")
