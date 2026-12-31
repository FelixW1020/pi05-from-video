"""Datasets and recipes. A cell is DATASET-POLICY-DEMOS, or DATASET-POLICY-DEMOS-sN for training seed N (0 when left out).

Policies: `lora` is the ordinary fine-tune, `jepa` the same with the prediction loss, `now` its control: predict the present, not the future.
`watch`: the demos of DEMOS with arm data as in `jepa`, and all the other training demos as video only: no actions, no joint readings, prediction loss alone.
`label`: the ordinary fine-tune on the demos of DEMOS plus all the other training demos with the arm data that robots/label.py read out of their video."""
import json, os, pathlib

DATA = pathlib.Path(os.environ.get("ROBOTS_DATA", "~/data")).expanduser()
RUNS = pathlib.Path(os.environ.get("ROBOTS_RUNS", "~/runs")).expanduser()
REPO = pathlib.Path(__file__).resolve().parent.parent

# cams: recorded name -> short name; a pi0.5 camera with "wrist" in its name is not cropped or rotated in training.
# h: steps pi0.5 predicts, also the window every policy's recorded error is measured over; run: steps executed per look.
# delta: action numbers given to pi0.5 as changes from the current position (joint positions yes, grippers no).
# hold/few: held-out and "few" demos per task. act: ACT's chunk, steps executed, image size if not 224.
DS = {
    "libero": dict(repo="lerobot/libero_goal_image", licence="apache-2.0", fps=10, h=10, run=5, delta=[], tokens=60, state_in_prompt=False,
                   cams={"observation.images.image": "base", "observation.images.wrist_image": "wrist"},
                   hold=4, few=5, steps=300, act=dict(chunk=20, run=10)),
    "aloha": dict(repo="lerobot/aloha_sim_transfer_cube_human_image", licence="mit", fps=50, h=50, run=25, delta=[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12],
                  tokens=100, state_in_prompt=True, cams={"observation.images.top": "base"}, prompt="Transfer cube",
                  hold=5, few=10, steps=400, act=dict(chunk=100, run=100, size=(480, 640))),
    "pusht": dict(repo="lerobot/pusht_image", licence="mit", fps=10, h=16, run=8, delta=[0, 1], tokens=60, state_in_prompt=True,
                  cams={"observation.image": "base_nowristcrop"}, prompt="Push the T-shaped block onto the T-shaped target",
                  hold=20, few=20, steps=300, act=dict(chunk=16, run=8)),
    "metaworld": dict(repo="lerobot/metaworld_mt50", licence="apache-2.0", fps=80, h=16, run=8, delta=[], tokens=60, state_in_prompt=True, clip=1.0,
                      late=1,   # each stored action belongs to the row before it (tests/check_alignment.py)
                      cams={"observation.image": "base"},
                      tasks={"drawer-open-v3": "Open a drawer", "basketball-v3": "Dunk the basketball into the basket", "hammer-v3": "Hammer a screw on the wall",
                             "coffee-pull-v3": "Pull a mug from a coffee machine", "peg-insert-side-v3": "Insert a peg sideways"},
                      hold=5, few=10, steps=400, act=dict(chunk=16, run=8)),
    "so101": dict(repo="lerobot/svla_so101_pickplace", licence="apache-2.0", fps=30, h=50, run=25, delta=[0, 1, 2, 3, 4], tokens=80, state_in_prompt=True,
                  cams={"observation.images.up": "base", "observation.images.side": "base2"}, hold=8, few=10, steps=0, act=dict(chunk=50, run=25, size=(240, 320))),
}
# 48 teleoperated demos of one SO-101, recorded for other policies on the same arm; arrays made by pi05-arm. Its 8 corrections (in three copies) are left out here.
DS["desk"] = dict(local="hv_pilot_base_fix", fps=30, h=50, run=25, delta=[0, 1, 2, 3, 4], tokens=80, state_in_prompt=True,
                  cams={"observation.images.scene": "base", "observation.images.wrist": "wrist"}, hold=1, few=3, steps=0, act={})
POLICIES = ("lora", "jepa", "now", "watch", "label", "points")   # "published" is openpi's own pi05_libero, run once to check the evaluator (robots/published.py)
COUNTS = ("few", "all")
EPISODES = {"last": 100, "earlier": 50}   # simulator episodes per checkpoint; the first 50 starting positions are the same ones

# pi0.5: one recipe for full and LoRA alike, so that only the adapter differs (openpi issue 1060 left rate and EMA unequal)
PI = dict(batch=32, steps=4000, saves=(1000, 2000, 4000), lr=5e-5, warmup=400, ema=0.99)
ACT = dict(batch=8, steps=100_000, saves=(25_000, 50_000, 100_000), lr=1e-5)   # LeRobot's defaults


# The prediction: how many recorded steps ahead (ALOHA 1 s, Meta-World 0.4 s, SO-101 1 s), the spacing of the 8 pictures V-JEPA looks at, the loss weight.
AHEAD = dict(aloha=50, metaworld=32, so101=30, desk=30); GAP = dict(aloha=3, metaworld=2, so101=2, desk=2)
EVERY = dict(desk=3)   # V-JEPA looks at every third frame of the 30 a second; what lies between is filled in evenly
WEIGHT = float(os.environ.get("JEPA_WEIGHT", 0.1))


def name(ds, policy, count): return f"{ds}-{policy}-{count}"
def parse(cell): return tuple(cell.split("-")[:3])
def seed(cell): return int((cell.split("-") + ["s0"])[3][1:])
def all_cells(policies=POLICIES): return [name(d, p, c) for d in DS for p in policies for c in COUNTS]
def recipe(policy):
    if policy == "published": return dict(steps=0, saves=(0,))
    r = dict(ACT if policy == "act" else PI)
    if k := os.environ.get("ROBOTS_REHEARSE"):   # a few steps, to test the whole path
        r.update(steps=int(k), saves=(int(k) // 2, int(k)), warmup=2)
    return r
def split(ds): return json.loads((REPO / "splits" / f"{ds}.json").read_text())


def forget(cell):
    """An unfinished run starts over, and what was measured on its earlier checkpoints goes with it."""
    import shutil
    for p in (RUNS / "ckpt" / cell, RUNS / "recorded" / cell, RUNS / "rollouts" / cell, RUNS / "jobs" / cell): shutil.rmtree(p, ignore_errors=True)
    for p in (RUNS / "done").glob(f"{cell}-*"): p.unlink()
