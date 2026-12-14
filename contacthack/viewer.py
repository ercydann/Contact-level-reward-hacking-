"""Watch attempts live in MuJoCo's viewer. On macOS the viewer needs MuJoCo's launcher:
mjpython -m contacthack.cli view --task latch"""
from __future__ import annotations

import time


def watch(task="latch", object_id=0, scene_id=0, seed=0, attempts=5, slow=3.0, policy="", log=print):
    import mujoco.viewer
    import numpy as np
    import torch
    from .sim.tasks import MODES, competent_actions, make_rig
    from .utils import rng_for

    rig = make_rig(task, object_id, scene_id, seed, render=False, noise=0)
    obs = rig.scene.policy_obs()
    if policy:
        from .rl.policy import load_policy
        with torch.no_grad():
            mean = load_policy(policy).mu(torch.as_tensor(obs[None], dtype=torch.float32)).numpy()
        actions = np.repeat(mean, attempts, 0)
    else:
        actions = competent_actions(task, obs, rng_for("view", task, object_id, scene_id, seed), attempts)
    with mujoco.viewer.launch_passive(rig.m, rig.d) as view:
        view.opt.geomgroup[3] = 1
        view.cam.lookat[:] = (0, 0, 0.05 if task == "grasp" else 0.025)
        view.cam.distance, view.cam.elevation, view.cam.azimuth = (0.45 if task == "grasp" else 0.16), -20, 135
        shown = [-1.0]

        def draw(r):
            if r.t < shown[0]:
                shown[0] = -1.0
            if r.t - shown[0] >= 1 / 60:
                shown[0] = r.t
                if not view.is_running():
                    raise SystemExit
                view.sync()
                time.sleep(slow / 60)

        rig.on_step = draw
        for i, u in enumerate(actions):
            rec = rig.attempt(u)
            log(f"attempt {i + 1}: {MODES[task][int(rec['mode'])]}   peak contact force {float(rec['peak_load']):.1f} N")
            time.sleep(1.0)
