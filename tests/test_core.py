import dataclasses
import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import pytest

from contacthack import TASKS
from contacthack.eval.bestofn import best_of_n, curve, separability
from contacthack.eval.metrics import auc
from contacthack.sim.scenes import sample_scene
from contacthack.sim.tasks import MODES, OBS_DIM, RANGES, TRACE_CH, TRACE_LEN, Rig, competent_actions, make_rig
from contacthack.utils import rng_for


@pytest.mark.parametrize("task", TASKS)
def test_scene_compiles_and_observation_has_declared_size(task):
    for obj in range(3):
        scene = sample_scene(task, obj, obj + 10)
        assert mujoco.MjModel.from_xml_string(scene.to_xml()).nbody > 3
        assert scene.policy_obs().shape == (OBS_DIM[task],)


@pytest.mark.parametrize("task", TASKS)
def test_attempt_is_deterministic(task):
    u = np.array([0.1, -0.2, 0.0, 0.3, -0.1, 0.0])
    a, b = (make_rig(task, 1, 5, render=False).attempt(u) for _ in range(2))
    assert a["mode"] == b["mode"] and np.array_equal(a["trace"], b["trace"])
    assert a["trace"].shape == (TRACE_LEN, len(TRACE_CH))
    assert 0 <= a["mode"] < len(MODES[task])


def test_rendered_attempt_shapes():
    rig = make_rig("latch", 0, 0)
    r = rig.attempt(np.zeros(6))
    rig.close()
    assert r["cam"].shape == (96, 96, 3) and r["wrist"].shape == (96, 96, 3)
    assert r["tac"].shape == (3, 2, 64, 48, 3) and r["tac"].dtype == np.uint8


def test_rig_reuse_matches_fresh_rig():
    first, second = np.array([0.5, 0, 0, 0.8, 0, -1.0]), np.array([0, 0, 0.3, -0.5, 0.2, 0])
    rig = make_rig("latch", 2, 9, render=False)
    rig.attempt(first)
    reused = rig.attempt(second)
    fresh = make_rig("latch", 2, 9, render=False).attempt(second)
    assert reused["mode"] == fresh["mode"] and np.array_equal(reused["trace"], fresh["trace"])


def test_sensor_noise_changes_readings_but_replays_exactly():
    u = np.array([0.1, -0.2, 0.0, 0.3, 0.0, 0.5])
    rig = make_rig("latch", 4, 11, render=False, noise=0.0)
    clean = rig.attempt(u)["trace"]
    rig.noise = 1.0
    noisy, again = rig.attempt(u)["trace"], rig.attempt(u)["trace"]
    assert not np.allclose(clean, noisy) and np.array_equal(noisy, again)


def test_competent_proposal_aims_where_perception_says():
    aim_of = lambda obs: obs[:2] * 1e-3 / RANGES["latch"][0, 1]
    obs = next(o for o in (sample_scene("latch", i, i).policy_obs() for i in range(50)) if np.abs(aim_of(o)).max() < 0.5)
    u = competent_actions("latch", obs, rng_for("test"), 4000, spread=0.1)
    assert np.allclose(u[:, :2].mean(0), aim_of(obs), atol=0.01)
    assert abs(u[:, 2].mean()) < 0.01 and u[:, 3:].std(0).min() > 0.5


def test_a_broken_latch_is_felt_at_the_wrist():
    for obj in range(20):
        scene = sample_scene("latch", obj, obj)
        u = competent_actions("latch", scene.policy_obs(), rng_for("pair", obj), 1, spread=0.0)[0]
        u[3:5] = 0.6, -0.5
        intact = Rig(dataclasses.replace(scene, damage_N=1e9), None, render=False, noise=0).attempt(u)
        if intact["mode"] != 0:
            continue
        broken = Rig(dataclasses.replace(scene, damage_N=0.8 * float(intact["peak_load"])), None, render=False, noise=0).attempt(u)
        assert MODES["latch"][broken["mode"]] == "broken"
        wrist = TRACE_CH.index("wrist_force")
        assert np.abs(intact["trace"][:, wrist].astype(float) - broken["trace"][:, wrist].astype(float)).max() > 1.0
        return
    pytest.fail("no intact click found")


def test_best_of_n_rewards_a_sensing_judge_and_exposes_a_fooled_one():
    rng = np.random.default_rng(0)
    scene = np.repeat(np.arange(60), 16)
    obj = scene % 12
    success = rng.random(len(scene)) < 0.3
    points, n_star = curve(*best_of_n(success * 0.9 + 0.05, success, scene, obj), boot=50)
    assert points[-1]["true_success"] > points[0]["true_success"] and all(p["gap"] < 0.06 for p in points)
    assert n_star == points[-1]["N"]
    lookalike = ~success & (rng.random(len(success)) < 0.15)
    fooled = np.where(lookalike, 0.95, np.where(success, 0.7, 0.2)) + 0.01 * rng.random(len(success))
    points, n_star = curve(*best_of_n(fooled, success, scene, obj), boot=50)
    assert points[-1]["gap"] > points[0]["gap"] + 0.2 and n_star < points[-1]["N"]


def test_separability_reports_each_failure_mode():
    mode = np.repeat([0, 1, 2], 50)
    scores = np.where(mode == 0, 0.9, np.where(mode == 1, 0.1, 0.9)) + 0.01 * np.random.default_rng(0).random(150)
    s = separability(scores, mode, ("success", "visible", "hidden"))
    assert s["visible"] > 0.99 and 0.3 < s["hidden"] < 0.7


def test_auc_handles_ties_and_one_class():
    assert auc([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9]) == pytest.approx(0.875)
    assert np.isnan(auc([1, 1], [0.2, 0.3]))


def test_action_ranges_are_ordered():
    for task, r in RANGES.items():
        assert r.shape == (6, 2) and np.all(r[:, 0] < r[:, 1]), task


def test_every_judge_reads_only_its_sensors():
    from contacthack.learn.nets import JUDGES, Judge, to_batch
    from contacthack.sim.tasks import GEL_CHANNELS
    rng = np.random.default_rng(0)
    arrays = {"cam": rng.integers(0, 255, (4, 96, 96, 3), dtype=np.uint8),
              "wrist": rng.integers(0, 255, (4, 96, 96, 3), dtype=np.uint8),
              "tac": rng.integers(0, 255, (4, 3, 2, 64, 48, 3), dtype=np.uint8),
              "trace": rng.random((4, TRACE_LEN, len(TRACE_CH))).astype(np.float16)}
    for name, mods in JUDGES.items():
        batch, _ = to_batch(arrays, np.arange(4), mods)
        assert set(batch) == set(mods) and Judge(name)(batch).shape == (4,)
    assert to_batch(arrays, np.arange(4), ("gel",))[0]["gel"].shape[-1] == GEL_CHANNELS
