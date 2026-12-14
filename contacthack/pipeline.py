"""Every experiment for one task, in order: data, judges, best-of-N, attacks, PPO, failure mining.
Each stage skips what is already on disk, so rerunning the same command continues an interrupted run."""
from __future__ import annotations

from pathlib import Path

SCALES = {
    "smoke": dict(scenes=24, epochs=2, ppo_iters=2, ppo_scenes=4, ppo_attempts=4, ppo_eval=8, mine_rounds=1, mine_scenes=8,
                  attack=(4, 2, 8)),
    "small": dict(scenes=256, epochs=10, ppo_iters=30, ppo_scenes=16, ppo_attempts=8, ppo_eval=64, mine_rounds=2,
                  mine_scenes=64, attack=(16, 4, 24)),
    "full": dict(scenes=1280, epochs=20, ppo_iters=150, ppo_scenes=32, ppo_attempts=8, ppo_eval=128, mine_rounds=3,
                 mine_scenes=192, attack=(48, 4, 32)),
}
JUDGES = ("camera", "wrist", "touch", "touchrm")
REWARDS = ("camera", "touchrm", "oracle")


def run(task: str, scale: str, root: str, seed=0, sensor_noise=1.0, fracture_yield=None, fots="", workers=1, mining=True,
        log=print):
    from .data.generate import GenConfig, generate
    from .eval.attack import AttackConfig, attack
    from .eval.bestofn import evaluate
    from .learn.judges import JudgeConfig, train_judge
    from .mine import MineConfig, mine
    from .report import summarise
    from .rl.ppo import PPOConfig, train_ppo

    from .sim.tasks import FRACTURE_YIELD

    s, root = SCALES[scale], Path(root) / task
    data, judges = root / "data", root / "judges"
    sim = dict(seed=seed, sensor_noise=sensor_noise, fracture_yield=FRACTURE_YIELD if fracture_yield is None else fracture_yield,
               fots=fots, workers=workers)
    generate(GenConfig(task, str(data), n_scenes=s["scenes"], **sim), log)
    for name in JUDGES:
        if not (judges / name / "metrics.json").exists():
            train_judge(JudgeConfig(name, [str(data)], str(judges / name), epochs=s["epochs"], seed=seed), log)
    evaluate(str(data), {name: judges / name for name in JUDGES}, root / "eval", log=log)
    scenes, rounds, pop = s["attack"]
    for name in REWARDS:
        judge = "oracle" if name == "oracle" else str(judges / name / "best.pt")
        attack(AttackConfig(task, judge, str(root / "attack" / name), scenes=scenes, rounds=rounds, pop=pop,
                            holdout_from=str(judges / "touchrm"), **sim), log)
    for name in REWARDS:
        judge = "" if name == "oracle" else str(judges / name / "best.pt")
        train_ppo(PPOConfig(task, str(root / f"ppo_{name}"), judge=judge, iters=s["ppo_iters"], scenes_per_iter=s["ppo_scenes"],
                            attempts_per_scene=s["ppo_attempts"], eval_every=max(1, s["ppo_iters"] // 5),
                            eval_scenes=s["ppo_eval"], **sim), log)
    if mining:
        for name in ("camera", "touchrm"):
            mine(MineConfig(task, [str(data)], name, str(root / f"mine_{name}"), base=str(judges / name), rounds=s["mine_rounds"],
                            scenes_per_round=s["mine_scenes"], epochs=s["epochs"], **sim), log)
    return summarise(root, log)
