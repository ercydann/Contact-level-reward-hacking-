import multiprocessing as mp
import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest
import torch

from contacthack.data.generate import GenConfig, generate
from contacthack.data.store import Dataset, shard_path
from contacthack.rl.ppo import PPO, PPOConfig, train_ppo
from contacthack.sim import workers


def test_generation_resumes_and_is_deterministic(tmp_path):
    cfg = GenConfig("peg", str(tmp_path / "d"), n_scenes=4, attempts=2, scenes_per_shard=2, workers=1)
    generate(cfg)
    before = Dataset(cfg.out, mmap=False)["success"].copy()
    untouched = shard_path(cfg.out, 0).stat().st_mtime_ns
    shard_path(cfg.out, 1).unlink()
    generate(cfg)
    assert shard_path(cfg.out, 0).stat().st_mtime_ns == untouched
    assert np.array_equal(before, Dataset(cfg.out, mmap=False)["success"])


def test_generation_refuses_mixed_configs(tmp_path):
    generate(GenConfig("peg", str(tmp_path / "d"), n_scenes=2, attempts=1, scenes_per_shard=2, workers=1))
    with pytest.raises(RuntimeError):
        generate(GenConfig("peg", str(tmp_path / "d"), n_scenes=2, attempts=3, scenes_per_shard=2, workers=1))


def test_ppo_resumes_exactly(tmp_path):
    options = dict(scenes_per_iter=2, attempts_per_scene=2, epochs=1, minibatch=4, eval_every=100, eval_scenes=2, workers=1)
    train_ppo(PPOConfig("peg", str(tmp_path / "whole"), iters=2, **options))
    interrupted = PPO(PPOConfig("peg", str(tmp_path / "split"), iters=2, **options))
    interrupted.cfg.iters = 1
    with mp.get_context("spawn").Pool(1, initializer=workers.init) as pool:
        interrupted.train(pool)
    resumed = PPO(PPOConfig("peg", str(tmp_path / "split"), iters=2, **options))
    assert resumed.it == 1
    with mp.get_context("spawn").Pool(1, initializer=workers.init) as pool:
        resumed.train(pool)
    a = torch.load(tmp_path / "whole" / "ckpt.pt", weights_only=False)["policy"]
    b = torch.load(tmp_path / "split" / "ckpt.pt", weights_only=False)["policy"]
    assert all(torch.equal(a[k], b[k]) for k in a)
