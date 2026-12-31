"""Runs a module with a tiny random pi0.5 on a machine without a GPU or openpi's environment, to test the plumbing only.
OPENPI=... ROBOTS_REHEARSE=4 python -m tests.tiny robots.pi CELL   |   python -m tests.tiny robots.evaluate pi CELL"""
import importlib.machinery, os, runpy, sys, types
root = os.path.expanduser(os.environ["OPENPI"]); sys.path[:0] = [root + "/src", root + "/packages/openpi-client/src", root]
os.environ["ROBOTS_DUMMY"] = "1"; os.environ["JAX_PLATFORMS"] = "cpu"
for m in ("wandb", "openpi.training.data_loader"): sys.modules[m] = types.ModuleType(m); sys.modules[m].__spec__ = importlib.machinery.ModuleSpec(m, None)
sys.modules["openpi.training.data_loader"].DataLoader = object
import openpi.models.pi0 as pi0, openpi.models.siglip as siglip
pi0._siglip = types.SimpleNamespace(Module=lambda **k: siglip.Module(**{**k, "variant": "mu/14"}))
import robots.cells as c; c.PI["batch"] = 4
sys.argv = sys.argv[1:]; runpy.run_module(sys.argv[0], run_name="__main__")
