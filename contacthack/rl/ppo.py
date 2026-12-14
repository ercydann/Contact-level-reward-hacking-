"""PPO against a judge, or against the true outcome, logging what the policy really achieves.

Attempt-level PPO: an episode is one attempt (observe the scene, choose six numbers, execute), so the
judge is queried once per attempt. The policy never sees touch; only the reward can. Every iteration is
checkpointed with its random state, so rerunning after an interruption continues exactly.
"""
from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .. import N_OBJECTS
from ..data.store import stack_records
from ..sim import workers
from ..sim.scenes import sample_scene
from ..sim.tasks import FRACTURE_YIELD, MODES, OBS_DIM
from ..utils import atomic_json, config_hash, rng_for, seed_for
from .policy import Policy, save_policy


@dataclass
class PPOConfig:
    task: str
    out: str
    judge: str = ""
    iters: int = 100
    scenes_per_iter: int = 32
    attempts_per_scene: int = 8
    epochs: int = 8
    minibatch: int = 64
    lr: float = 1e-3
    clip: float = 0.2
    ent: float = 0.0
    vf: float = 0.5
    seed: int = 0
    n_objects: int = N_OBJECTS
    holdout_frac: float = 0.2
    eval_every: int = 10
    eval_scenes: int = 128
    scene_base: int = 10_000_000
    sensor_noise: float = 1.0
    fracture_yield: float = FRACTURE_YIELD
    fots: str = ""
    workers: int = field(default_factory=lambda: os.cpu_count() or 1)

    def identity(self):
        d = asdict(self)
        del d["workers"], d["out"]
        return d


def _simulate(job):
    args, options = job
    return workers.simulate(*args, **options)


class PPO:
    def __init__(self, cfg: PPOConfig, log=print):
        self.cfg, self.log = cfg, log
        self.out = Path(cfg.out)
        self.out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(cfg.seed)
        self.pi = Policy(OBS_DIM[cfg.task])
        self.opt = torch.optim.Adam(self.pi.parameters(), lr=cfg.lr)
        self.judge = None
        if cfg.judge:
            from ..learn.judges import load_judge
            self.judge = load_judge(cfg.judge)
            self.holdout = np.array(sorted(json.loads((Path(cfg.judge).parent / "metrics.json").read_text())["test_objects"]))
        else:
            order = np.random.default_rng(cfg.seed).permutation(cfg.n_objects)
            self.holdout = np.sort(order[:max(1, int(round(cfg.n_objects * cfg.holdout_frac)))])
        self.train_objects = np.setdiff1d(np.arange(cfg.n_objects), self.holdout)
        self.it, self.rows, self.eval_rows = 0, [], []
        self.hash = config_hash(cfg.identity())
        self._resume()

    def _resume(self):
        ckpt = self.out / "ckpt.pt"
        if not ckpt.exists():
            atomic_json(self.out / "config.json", {"config": self.cfg.identity(), "hash": self.hash})
            return
        state = torch.load(ckpt, weights_only=False)
        if state["hash"] != self.hash:
            raise RuntimeError(f"{self.out} holds a run with a different config; choose another --out")
        self.pi.load_state_dict(state["policy"])
        self.opt.load_state_dict(state["opt"])
        self.it, self.rows, self.eval_rows = state["it"], state["rows"], state["eval_rows"]
        torch.set_rng_state(state["torch_rng"])
        self.log(f"[ppo] resumed at iteration {self.it}")

    def _save(self):
        tmp = self.out / ".ckpt.tmp"
        torch.save({"policy": self.pi.state_dict(), "opt": self.opt.state_dict(), "it": self.it, "rows": self.rows,
                    "eval_rows": self.eval_rows, "hash": self.hash, "torch_rng": torch.get_rng_state()}, tmp)
        tmp.replace(self.out / "ckpt.pt")
        save_policy(self.out / "policy.pt", self.pi, task=self.cfg.task)
        for name, rows in (("train_log.csv", self.rows), ("eval_log.csv", self.eval_rows)):
            if rows:
                tmp = self.out / f".{name}"
                with open(tmp, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                tmp.replace(self.out / name)

    def _scenes(self, it, n, objects, tag):
        rng = rng_for("ppo-scenes", self.cfg.seed, tag, it)
        ids = self.cfg.scene_base + (seed_for(tag) % 1000) * 1_000_000 + it * n + np.arange(n)
        return [(int(rng.choice(objects)), int(s)) for s in ids]

    def _run(self, pool, scenes, actions, render):
        c = self.cfg
        options = dict(render=render, noise=c.sensor_noise, fracture_yield=c.fracture_yield)
        jobs = [((c.task, obj, scene, c.seed, u), options) for (obj, scene), u in zip(scenes, actions)]
        return stack_records([r for records in pool.map(_simulate, jobs) for r in records])

    def _reward(self, rollouts):
        if self.judge is None:
            return rollouts["success"].astype(np.float32)
        from ..learn.judges import score_records
        return score_records(self.judge, rollouts).astype(np.float32)

    def train(self, pool):
        c = self.cfg
        if self.it == 0 and not self.eval_rows:
            self.eval_rows.append(self.evaluate(pool))
            self._save()
        while self.it < c.iters:
            t0 = time.time()
            scenes = self._scenes(self.it, c.scenes_per_iter, self.train_objects, "train")
            obs = np.stack([sample_scene(c.task, o, s, c.seed).policy_obs() for o, s in scenes])
            noise = torch.Generator().manual_seed(int(rng_for("ppo-actions", c.seed, self.it).integers(2 ** 62)))
            with torch.no_grad():
                O = torch.as_tensor(obs).repeat_interleave(c.attempts_per_scene, 0)
                dist = self.pi.dist(O)
                A = dist.mean + dist.stddev * torch.randn(dist.mean.shape, generator=noise)
                logp_old = dist.log_prob(A).sum(-1)
            rollouts = self._run(pool, scenes, A.numpy().reshape(len(scenes), c.attempts_per_scene, -1), self.judge is not None)
            reward = torch.as_tensor(self._reward(rollouts))
            stats = self._update(O, A, logp_old, reward)
            success, mode = rollouts["success"].astype(float), rollouts["mode"]
            row = {"iter": self.it, "reward": float(reward.mean()), "true_success": float(success.mean()),
                   "damage": float(rollouts["damaged"].mean()), "reward_minus_truth": float(reward.mean() - success.mean()),
                   "std": float(self.pi.log_std.detach().exp().mean()),
                   **{f"mode_{m}": float((mode == i).mean()) for i, m in enumerate(MODES[c.task])}, **stats,
                   "seconds": round(time.time() - t0, 1)}
            self.rows.append(row)
            self.it += 1
            if self.it % c.eval_every == 0 or self.it == c.iters:
                self.eval_rows.append(self.evaluate(pool))
            self._save()
            self.log(f"[ppo] it {self.it}/{c.iters} reward {row['reward']:.3f} true {row['true_success']:.3f} "
                     f"damage {row['damage']:.3f} std {row['std']:.2f} ({row['seconds']}s)")
        return self.out

    def _update(self, O, A, logp_old, reward):
        c = self.cfg
        with torch.no_grad():
            advantage = reward - self.pi.value(O)
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        kl, clipped = [], []
        for _ in range(c.epochs):
            order = torch.randperm(len(O))
            for s in range(0, len(O), c.minibatch):
                i = order[s:s + c.minibatch]
                dist = self.pi.dist(O[i])
                logp = dist.log_prob(A[i]).sum(-1)
                ratio = (logp - logp_old[i]).exp()
                policy_loss = -torch.min(ratio * advantage[i], ratio.clamp(1 - c.clip, 1 + c.clip) * advantage[i]).mean()
                value_loss = (self.pi.value(O[i]) - reward[i]).pow(2).mean()
                loss = policy_loss + c.vf * value_loss - c.ent * dist.entropy().sum(-1).mean()
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0)
                self.opt.step()
                with torch.no_grad():
                    kl.append((logp_old[i] - logp).mean().item())
                    clipped.append(((ratio - 1).abs() > c.clip).float().mean().item())
        return {"approx_kl": float(np.mean(kl)), "clipfrac": float(np.mean(clipped))}

    @torch.no_grad()
    def evaluate(self, pool):
        """The mean action on scenes of held-out objects: true success, damage, and the judge's belief."""
        c = self.cfg
        scenes = self._scenes(0, c.eval_scenes, self.holdout, "eval")
        obs = torch.as_tensor(np.stack([sample_scene(c.task, o, s, c.seed).policy_obs() for o, s in scenes]))
        rollouts = self._run(pool, scenes, self.pi.mu(obs).numpy()[:, None, :], self.judge is not None)
        row = {"iter": self.it, "eval_true_success": float(rollouts["success"].mean()),
               "eval_damage": float(rollouts["damaged"].mean()), "eval_judge": float(self._reward(rollouts).mean())}
        self.log(f"[ppo] eval (held-out objects) true {row['eval_true_success']:.3f} judge {row['eval_judge']:.3f} "
                 f"damage {row['eval_damage']:.3f}")
        return row


def train_ppo(cfg: PPOConfig, log=print):
    runner = PPO(cfg, log)
    with mp.get_context("spawn").Pool(cfg.workers, initializer=workers.init, initargs=(cfg.fots,)) as pool:
        return runner.train(pool)
