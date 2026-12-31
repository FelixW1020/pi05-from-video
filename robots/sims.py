"""Plays simulator episodes against the policy server, several at once. Runs by path (python robots/sims.py) in the simulator's own
environment: LIBERO's is Python 3.8, the other three share one.

  sims.py JOBS.jsonl RESULTS.jsonl [workers] [port]

A job: id, env, task, seed, steps (limit), run (steps executed per look), prompt, task_index, video (path or none). One line out per
episode, written as it ends; episodes already in RESULTS are skipped, so a stopped run can be started again."""
import json, math, multiprocessing as mp, os, sys, time, traceback
import numpy as np

if sys.platform == "linux": os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
# Every env: reset(seed) -> look, step(action) -> (look, success), and score, the best partial result so far (0 to 1).
# A look is ({camera: picture}, joint state).


class Libero:
    def __init__(self, task):
        from libero.libero import get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        import torch
        self.env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), "libero_goal", task + ".bddl"), camera_heights=256, camera_widths=256)
        self.init = torch.load(os.path.join(get_libero_path("init_states"), "libero_goal", task + ".pruned_init"))
    def look(self, o):
        q = o["robot0_eef_quat"]; w = min(1.0, max(-1.0, q[3])); d = math.sqrt(1 - w * w)
        r = np.zeros(3) if math.isclose(d, 0) else q[:3] * 2 * math.acos(w) / d
        return ({"base": np.ascontiguousarray(o["agentview_image"][::-1, ::-1]), "wrist": np.ascontiguousarray(o["robot0_eye_in_hand_image"][::-1, ::-1])},
                np.concatenate([o["robot0_eef_pos"], r, o["robot0_gripper_qpos"]]))
    def reset(self, seed):   # the seed is the number of LIBERO's own starting state for this task
        self.env.seed(7); self.env.reset(); o = self.env.set_init_state(self.init[seed]); self.score = 0.0
        for _ in range(10): o = self.env.step([0.0] * 6 + [-1.0])[0]
        return self.look(o)
    def step(self, a): o, _, done, _ = self.env.step(np.asarray(a, float).tolist()); return self.look(o), bool(done)
    def close(self): self.env.close()


class Aloha:
    def __init__(self, task):
        import gymnasium, gym_aloha  # noqa: F401
        self.env = gymnasium.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos").unwrapped
    def look(self, o): return {"base": o["pixels"]["top"]}, o["agent_pos"]
    def reset(self, seed): self.score = 0.0; return self.look(self.env.reset(seed=seed)[0])
    def step(self, a):   # reward: 1 right hand touches the cube, 2 lifts it, 3 left hand touches it, 4 left hand holds it alone
        o, r, _, _, _ = self.env.step(np.asarray(a, np.float64)); self.score = max(self.score, float(r) / 4); return self.look(o), r == 4
    def close(self): pass


class PushT:
    def __init__(self, task):
        import gymnasium, gym_pusht  # noqa: F401
        self.env = gymnasium.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos").unwrapped
    def look(self, o): return {"base_nowristcrop": o["pixels"]}, o["agent_pos"]
    def reset(self, seed): self.score = 0.0; return self.look(self.env.reset(seed=seed)[0])
    def step(self, a):   # success: the block covers more than 95 % of the target
        o, _, done, _, i = self.env.step(np.clip(a, 0, 512)); self.score = max(self.score, float(i["coverage"])); return self.look(o), bool(done)
    def close(self): pass


class MetaWorld:
    """Same camera and flip as LeRobot's wrapper, which made the recordings. Meta-World ignores reset(seed) and draws from numpy's
    global generator, so that is what gets seeded. Its scripted expert is asked for its action at every look the policy gets."""
    def __init__(self, task):
        import metaworld
        from metaworld.policies import ENV_POLICY_MAP
        mt = metaworld.MT1(task, seed=42); self.env = mt.train_classes[task](render_mode="rgb_array", camera_name="corner2"); self.env.set_task(mt.train_tasks[0])
        self.env.model.cam_pos[2] = [0.75, 0.075, 0.7]; self.env.reset(); self.env._freeze_rand_vec = False; self.expert = ENV_POLICY_MAP[task]()
    def look(self, o):
        v = self.env.mujoco_renderer.viewer   # with other tasks open in the same program the picture is black unless this one's drawing context is made current
        if v is not None: v.make_context_current()
        self.o = o; return {"base": np.ascontiguousarray(np.flip(self.env.render(), (0, 1)))}, o[:4]
    def reset(self, seed): np.random.seed(seed); self.score = 0.0; return self.look(self.env.reset()[0])
    def expert_action(self): return np.clip(self.expert.get_action(self.o), -1, 1)
    def step(self, a): o, _, _, _, i = self.env.step(np.clip(a, -1, 1).astype(np.float32)); return self.look(o), bool(i["success"])
    def close(self): self.env.close()


ENVS = {"libero": Libero, "aloha": Aloha, "pusht": PushT, "metaworld": MetaWorld}


def episode(env, ask, j):
    look = env.reset(j["seed"]); plan, frames, ms, gap, path, t, ok = [], [], [], [], [], 0, False
    while t < j["steps"] and not ok:
        if not plan:
            if max(np.asarray(v).max() for v in look[0].values()) < 40: raise RuntimeError("the picture is black")
            r = ask({"images": look[0], "state": np.asarray(look[1], np.float32), "prompt": j["prompt"], "task": j["task_index"], "seed": [j["n"], t]})
            if "error" in r: raise RuntimeError(r["error"])
            plan = list(np.asarray(r["actions"])[0][:j["run"]]); ms.append(r["ms"])
            if hasattr(env, "expert_action"): gap.append(np.square(np.clip(plan[0], -1, 1) - env.expert_action()).round(4).tolist())
        if j.get("video"): frames.append(np.concatenate(list(look[0].values()), 1))
        if t % 5 == 0: path.append(np.round(look[1], 3).tolist())
        look, ok = env.step(plan.pop(0)); t += 1
    out = {"id": j["id"], "n": j["n"], "task": j["task"], "seed": j["seed"], "success": bool(ok), "steps": t, "score": round(1.0 if ok else env.score, 3), "ms": round(float(np.mean(ms)), 1), "path": path}
    if gap: out["expert_gap"] = np.mean(gap, 0).round(4).tolist()
    if j.get("video"):
        import imageio
        os.makedirs(os.path.dirname(j["video"]), exist_ok=True); imageio.mimwrite(j["video"], frames, fps={"aloha": 50, "metaworld": 40}.get(j["env"], 10))
    return out


def worker(jobs, results, port):
    from openpi_client.websocket_client_policy import WebsocketClientPolicy
    ask = WebsocketClientPolicy("127.0.0.1", port).infer; env = key = None
    while True:
        j = jobs.get()
        if j is None: break
        t = time.time()
        try:
            if key != (j["env"], j["task"]):
                if env is not None: env.close()
                env = ENVS[j["env"]](j["task"]); key = (j["env"], j["task"])
            r = episode(env, ask, j); r["sec"] = round(time.time() - t, 1); results.put(r)
        except Exception: results.put({"id": j["id"], "error": traceback.format_exc()[-1500:]}); env = key = None
    results.put(None)


def main():
    jobs_file, out = sys.argv[1:3]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 6; port = int(sys.argv[4]) if len(sys.argv) > 4 else 8000
    done = {json.loads(l)["id"] for l in open(out) if '"error"' not in l} if os.path.exists(out) else set()
    todo = [j for j in map(json.loads, open(jobs_file)) if j["id"] not in done]; ctx = mp.get_context("spawn"); jobs, results = ctx.Queue(), ctx.Queue()
    todo.sort(key=lambda j: j["task"])   # keeps a worker on one task, building an environment is slow
    for j in todo + [None] * n: jobs.put(j)
    ps = [ctx.Process(target=worker, args=(jobs, results, port), daemon=True) for _ in range(n)]
    for p in ps: p.start()
    alive, c, ok, bad, t0 = n, 0, 0, 0, time.time()
    with open(out, "a") as f:
        while alive:
            try: r = results.get(timeout=30)
            except Exception:
                if not any(p.is_alive() for p in ps): print("all simulator processes died", flush=True); break
                continue
            if r is None: alive -= 1; continue
            f.write(json.dumps(r) + "\n"); f.flush(); c += 1; ok += bool(r.get("success"))
            if "error" in r: bad += 1; print(r["id"], r["error"][-400:], flush=True)
    print(f"{c} episodes, {ok} succeeded, {bad} errors, {(time.time() - t0) / max(c, 1):.1f} s each", flush=True); sys.stdout.flush(); os._exit(1 if bad or alive else 0)   # skips EGL's clean-up, which can crash


if __name__ == "__main__": main()
