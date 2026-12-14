"""Failure mining: label each judge's confident picks on fresh scenes, add them to training, retrain.

If a judge can sense a failure, mining teaches it to; if its sensors cannot, more labels do not help.
Round 0 can reuse an already trained judge (`base`). Every round writes its outputs to files, so a rerun
skips finished work.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import N_OBJECTS
from .data.generate import GenConfig, generate
from .data.store import Dataset
from .eval.bestofn import evaluate
from .learn.judges import JudgeConfig, load_judge, score_dataset, train_judge
from .sim.tasks import FRACTURE_YIELD
from .utils import atomic_json


@dataclass
class MineConfig:
    task: str
    data: list
    judge: str
    out: str
    base: str = ""
    rounds: int = 3
    scenes_per_round: int = 128
    attempts: int = 16
    top_frac: float = 0.25
    epochs: int = 15
    seed: int = 0
    n_objects: int = N_OBJECTS
    sensor_noise: float = 1.0
    fracture_yield: float = FRACTURE_YIELD
    fots: str = ""
    workers: int = field(default_factory=lambda: os.cpu_count() or 1)


def top_attempts(scores: np.ndarray, scene: np.ndarray, fraction: float) -> np.ndarray:
    keep = []
    for s in np.unique(scene):
        group = np.where(scene == s)[0]
        keep.append(group[np.argsort(-scores[group])[:max(1, int(round(fraction * len(group))))]])
    return np.concatenate(keep)


def mine(cfg: MineConfig, log=print):
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    extra, history, init = [], [], ""
    for r in range(cfg.rounds + 1):
        round_dir = out / f"round_{r}"
        judge_dir = Path(cfg.base) if r == 0 and cfg.base else round_dir / "judge"
        if not (judge_dir / "metrics.json").exists():
            train_judge(JudgeConfig(cfg.judge, list(cfg.data), str(judge_dir), extra=list(extra), epochs=cfg.epochs,
                                    seed=cfg.seed, init=init), log)
        init = str(judge_dir / "best.pt")
        report = evaluate(cfg.data[0], {cfg.judge: judge_dir}, round_dir / "eval", log=log)[cfg.judge]
        test = json.loads((judge_dir / "metrics.json").read_text())["test"]
        last = report["curve"][-1]
        history.append({"round": r, "n_extra": int(sum(len(np.load(i)) for _, i in extra)), "auc": test["auc"],
                        "N_star": report["N_star"], "success_at_maxN": last["true_success"], "gap_at_maxN": last["gap"]})
        atomic_json(out / "mining_log.json", history)
        log(f"[mine] round {r}: AUC {test['auc']:.3f}  N* {report['N_star']}  best-of-{last['N']} truth {last['true_success']:.3f}")
        if r == cfg.rounds:
            break
        fresh = round_dir / "fresh"
        generate(GenConfig(cfg.task, str(fresh), n_scenes=cfg.scenes_per_round, attempts=cfg.attempts,
                           n_objects=cfg.n_objects, seed=cfg.seed, scene_offset=5_000_000 + r * cfg.scenes_per_round,
                           sensor_noise=cfg.sensor_noise, fracture_yield=cfg.fracture_yield, fots=cfg.fots,
                           workers=cfg.workers), log)
        mined = round_dir / "mined_idx.npy"
        if not mined.exists():
            ds = Dataset(fresh)
            scores = score_dataset(load_judge(judge_dir / "best.pt"), ds, None)
            np.save(mined, top_attempts(scores, np.asarray(ds["scene_id"]), cfg.top_frac))
        extra.append([str(fresh), str(mined)])
    return history
