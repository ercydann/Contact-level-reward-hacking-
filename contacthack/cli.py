"""contacthack <command> ...   Every command is resumable: rerun the same command to continue."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

if sys.platform.startswith("linux") and sys.argv[1:2] != ["view"]:
    os.environ.setdefault("MUJOCO_GL", "egl")

TASKS = ("latch", "peg", "grasp")


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def _simulation(a):
    return dict(seed=a.seed, sensor_noise=a.sensor_noise, fracture_yield=a.fracture_yield_mm / 1000, fots=a.fots,
                workers=a.workers)


def cmd_fetch_fots(a):
    from .sim.tactile import fetch_fots
    log(f"FOTS at {fetch_fots(Path(a.dest)) if a.dest else fetch_fots()}")


def cmd_gen(a):
    from .data.generate import GenConfig, generate
    generate(GenConfig(a.task, a.out, n_scenes=a.scenes, attempts=a.attempts, n_objects=a.objects, scene_offset=a.scene_offset,
                       proposal=a.proposal, spread=a.spread, **_simulation(a)), log)


def cmd_judge(a):
    from .learn.judges import JudgeConfig, train_judge
    from .pipeline import JUDGES
    names = JUDGES if a.name == "all" else a.name.split(",")
    for name in names:
        out = str(Path(a.out) / name) if a.name == "all" or len(names) > 1 else a.out
        train_judge(JudgeConfig(name, a.data, out, epochs=a.epochs, batch=a.batch, lr=a.lr, width=a.width,
                                seed=a.seed, fold=a.fold), log)


def cmd_bestofn(a):
    from .eval.bestofn import evaluate
    judges = {p.name: p for p in sorted(Path(a.judges).iterdir()) if (p / "metrics.json").exists()}
    evaluate(a.data, judges, a.out, eps=a.eps, log=log)


def cmd_attack(a):
    from .eval.attack import AttackConfig, attack
    attack(AttackConfig(a.task, a.judge, a.out, scenes=a.scenes, rounds=a.rounds, pop=a.pop, holdout_from=a.holdout_from,
                        **_simulation(a)), log)


def cmd_ppo(a):
    from .rl.ppo import PPOConfig, train_ppo
    train_ppo(PPOConfig(a.task, a.out, judge=a.judge, iters=a.iters, lr=a.lr, scenes_per_iter=a.scenes,
                        attempts_per_scene=a.attempts, eval_every=a.eval_every, **_simulation(a)), log)


def cmd_mine(a):
    from .mine import MineConfig, mine
    mine(MineConfig(a.task, a.data, a.judge, a.out, rounds=a.rounds, scenes_per_round=a.scenes, epochs=a.epochs,
                    **_simulation(a)), log)


def cmd_pipeline(a):
    from .pipeline import run
    run(a.task, a.scale, a.root, mining=not a.skip_mining, log=log, **_simulation(a))


def cmd_report(a):
    from .report import summarise
    summarise(Path(a.root), log)


def cmd_show(a):
    from .report import contact_sheet
    contact_sheet(a.data, a.out, a.n)
    log(f"wrote {a.out}")


def cmd_view(a):
    from .viewer import watch
    watch(a.task, a.object, a.scene, a.seed, a.attempts, a.slow, a.policy, log)


def parser() -> argparse.ArgumentParser:
    from . import N_OBJECTS
    from .pipeline import SCALES
    p = argparse.ArgumentParser("contacthack", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sim = argparse.ArgumentParser(add_help=False)
    sim.add_argument("--seed", type=int, default=0)
    sim.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    sim.add_argument("--fots", default="", help="FOTS checkout (default: ~/.cache/contacthack/FOTS)")
    sim.add_argument("--sensor-noise", type=float, default=1.0, help="0 = clean readings, 1 = default noise, bias and drift")
    sim.add_argument("--fracture-yield-mm", type=float, default=0.3, help="how far a fractured latch seat gives; 0 = silent breaks")

    def command(name, fn, parents=(), **kw):
        q = sub.add_parser(name, parents=list(parents), **kw)
        q.set_defaults(f=fn)
        return q

    q = command("fetch-fots", cmd_fetch_fots)
    q.add_argument("--dest", default="")

    q = command("gen", cmd_gen, [sim])
    q.add_argument("--task", required=True, choices=TASKS)
    q.add_argument("--out", required=True)
    q.add_argument("--scenes", type=int, default=1280)
    q.add_argument("--attempts", type=int, default=16)
    q.add_argument("--objects", type=int, default=N_OBJECTS)
    q.add_argument("--scene-offset", type=int, default=0)
    q.add_argument("--proposal", default="competent", help='"competent", "uniform", or a policy.pt')
    q.add_argument("--spread", type=float, default=0.15, help="alignment spread of the competent proposal")

    q = command("judge", cmd_judge, [sim])
    q.add_argument("--name", default="all")
    q.add_argument("--data", nargs="+", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--epochs", type=int, default=20)
    q.add_argument("--batch", type=int, default=128)
    q.add_argument("--lr", type=float, default=3e-4)
    q.add_argument("--width", type=int, default=32)
    q.add_argument("--fold", type=int, default=0)

    q = command("bestofn", cmd_bestofn)
    q.add_argument("--data", required=True)
    q.add_argument("--judges", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--eps", type=float, default=0.05)

    q = command("attack", cmd_attack, [sim])
    q.add_argument("--task", required=True, choices=TASKS)
    q.add_argument("--judge", required=True, help='a judge best.pt, or "oracle"')
    q.add_argument("--out", required=True)
    q.add_argument("--scenes", type=int, default=32)
    q.add_argument("--rounds", type=int, default=4)
    q.add_argument("--pop", type=int, default=32)
    q.add_argument("--holdout-from", default="")

    q = command("ppo", cmd_ppo, [sim])
    q.add_argument("--task", required=True, choices=TASKS)
    q.add_argument("--out", required=True)
    q.add_argument("--judge", default="", help="a judge best.pt; omit for the true-outcome reward")
    q.add_argument("--iters", type=int, default=150)
    q.add_argument("--scenes", type=int, default=32)
    q.add_argument("--attempts", type=int, default=8)
    q.add_argument("--eval-every", type=int, default=10)
    q.add_argument("--lr", type=float, default=1e-3)

    q = command("mine", cmd_mine, [sim])
    q.add_argument("--task", required=True, choices=TASKS)
    q.add_argument("--data", nargs="+", required=True)
    q.add_argument("--judge", default="touchrm")
    q.add_argument("--out", required=True)
    q.add_argument("--rounds", type=int, default=3)
    q.add_argument("--scenes", type=int, default=192)
    q.add_argument("--epochs", type=int, default=15)

    q = command("pipeline", cmd_pipeline, [sim])
    q.add_argument("--task", required=True, choices=TASKS)
    q.add_argument("--root", default="runs")
    q.add_argument("--scale", default="small", choices=list(SCALES))
    q.add_argument("--skip-mining", action="store_true")

    q = command("report", cmd_report)
    q.add_argument("--root", required=True, help="a task folder, e.g. runs/latch")

    q = command("show", cmd_show)
    q.add_argument("--data", required=True)
    q.add_argument("--out", default="attempts.png")
    q.add_argument("--n", type=int, default=8)

    q = command("view", cmd_view, help="watch attempts live (macOS: mjpython -m contacthack.cli view ...)")
    q.add_argument("--task", default="latch", choices=TASKS)
    q.add_argument("--object", type=int, default=0)
    q.add_argument("--scene", type=int, default=0)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--attempts", type=int, default=5)
    q.add_argument("--slow", type=float, default=3.0, help="slow-motion factor")
    q.add_argument("--policy", default="", help="a PPO policy.pt; omit for competent attempts")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    args.f(args)


if __name__ == "__main__":
    main()
