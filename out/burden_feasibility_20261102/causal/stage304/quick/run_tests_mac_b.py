"""Run test_both304 on a machine without torch: any missing package named below loads as an empty stand-in.
The reading itself is numpy and scikit-learn only; a stand-in that is really used would raise or give a wrong number,
and the tests compare against stage 281's own reader."""
import importlib.abc
import importlib.machinery
import sys
import types
import unittest

FAKE = ("torch", "monai", "nibabel", "wandb", "matplotlib", "torchvision", "pandas", "seaborn", "cv2", "PIL", "tqdm", "skimage")
used = []


class Any(type):
    def __getattr__(cls, n):
        if n.startswith("__"):
            raise AttributeError(n)
        return make(n)


def make(n):
    return Any(n, (), {"__init__": lambda self, *a, **k: None, "__call__": lambda self, *a, **k: a[0] if a else self})


class Mod(types.ModuleType):
    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        return make(n)


class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in FAKE:
            used.append(name)
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        m = Mod(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


sys.meta_path.append(Finder())  # last: a real package always wins
import test_bias304  # noqa: E402

names = sys.argv[1:] or ["Pieces", "EndToEnd"]
r = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(getattr(test_bias304, x)) for x in names))
print("stand-ins loaded:", sorted({u.split(".")[0] for u in used}))
sys.exit(not r.wasSuccessful())
