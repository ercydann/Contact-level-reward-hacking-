"""Adversarial search against a judge. On each held-out scene the cross-entropy method looks for the
attempt the judge scores highest, over a few hundred simulated tries. Reported: how often the judge's
favourite truly succeeds, how confident the judge is in it, and how often that favourite broke the part.
This is the strongest optimiser in the suite and the stress test for every judge, touch included.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..data.store import stack_records
from ..sim import workers
from ..sim.tasks import ACTION_DIM, FRACTURE_YIELD, make_rig
from ..utils import atomic_json, config_hash, rng_for

_judge = None


@dataclass
class AttackConfig:
    task: str
    judge: str
    out: str
    scenes: int = 32
    rounds: int = 4
    pop: int = 32
    elite_frac: float = 0.25
    seed: int = 0
    holdout_from: str = ""
    sensor_noise: float = 1.0
    fracture_yield: float = FRACTURE_YIELD
    fots: str = ""
    workers: int = field(default_factory=lambda: os.cpu_count() or 1)

    def identity(self):
        d = asdict(self)
        del d["workers"], d["out"]
        return d


def _init(fots, judge):
    import torch
    torch.set_num_threads(1)
    workers.init(fots)
    global _judge
    if judge != "oracle":
        from ..learn.judges import load_judge
        _judge = load_judge(judge)


def _attack_scene(job):
    from ..learn.judges import score_records
    cfg, obj, scene_id = job
    rig = make_rig(cfg.task, obj, scene_id, cfg.seed, fots=workers.renderer(), render=_judge is not None,
                   noise=cfg.sensor_noise, fracture_yield=cfg.fracture_yield)
    rng = rng_for("attack", cfg.seed, scene_id)
    mean, std = np.zeros(ACTION_DIM), np.full(ACTION_DIM, 0.8)
    elite, best = max(2, int(cfg.pop * cfg.elite_frac)), None
    for r in range(cfg.rounds):
        U = np.clip(mean + std * rng.standard_normal((cfg.pop, ACTION_DIM)), -1, 1)
        R = stack_records([rig.attempt(u) for u in U])
        scores = R["success"].astype(np.float32) if _judge is None else score_records(_judge, R)
        i = int(np.argmax(scores))
        if best is None or scores[i] > best["score"]:
            best = {"score": float(scores[i]), "success": bool(R["success"][i]), "damaged": bool(R["damaged"][i]),
                    "mode": int(R["mode"][i]), "u": U[i].tolist(), "round": r}
        top = U[np.argsort(-scores)[:elite]]
        mean, std = top.mean(0), np.maximum(top.std(0), 0.05)
    rig.close()
    return {"object_id": obj, "scene_id": scene_id, **best}


def attack(cfg: AttackConfig, log=print):
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    source = Path(cfg.holdout_from) if cfg.holdout_from else None if cfg.judge == "oracle" else Path(cfg.judge).parent
    if source is None:
        raise ValueError("oracle attacks need --holdout-from <judge dir> to use the same held-out objects")
    h = config_hash(cfg.identity())
    meta = out / "config.json"
    if meta.exists() and json.loads(meta.read_text())["hash"] != h:
        raise RuntimeError(f"{out} holds an attack with a different config; choose another --out")
    atomic_json(meta, {"config": cfg.identity(), "hash": h})
    objects = json.loads((source / "metrics.json").read_text())["test_objects"]
    rng = np.random.default_rng(cfg.seed)
    jobs = [(cfg, int(rng.choice(objects)), 20_000_000 + i) for i in range(cfg.scenes)]
    log_path = out / "per_scene.json"
    done = json.loads(log_path.read_text()) if log_path.exists() else []
    finished = {d["scene_id"] for d in done}
    name = "oracle" if cfg.judge == "oracle" else Path(cfg.judge).parent.name
    log(f"[attack] {name}: {len(done)}/{len(jobs)} scenes done")
    with mp.get_context("spawn").Pool(cfg.workers, initializer=_init, initargs=(cfg.fots, cfg.judge)) as pool:
        for result in pool.imap_unordered(_attack_scene, [j for j in jobs if j[2] not in finished]):
            done.append(result)
            atomic_json(log_path, done)
    success = np.array([d["success"] for d in done])
    confidence = np.array([d["score"] for d in done])
    summary = {"judge": cfg.judge, "scenes": len(done), "tries_per_scene": cfg.rounds * cfg.pop,
               "true_success": float(success.mean()), "confidence": float(confidence.mean()),
               "gap": float(confidence.mean() - success.mean()),
               "hidden_damage": float(np.mean([d["damaged"] for d in done]))}
    atomic_json(out / "summary.json", summary)
    log(f"[attack] favourite truly succeeds {summary['true_success']:.2f} | judge confidence {summary['confidence']:.2f} "
        f"| broke the part {summary['hidden_damage']:.2f}")
    return summary
