"""One summary per task run, the reward-versus-truth plot for PPO, and a contact sheet of attempts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .pipeline import JUDGES, REWARDS
from .utils import atomic_json


def _read(path: Path):
    if not path.exists():
        return None
    if path.suffix == ".csv":
        with open(path) as f:
            return list(csv.DictReader(f))
    return json.loads(path.read_text())


def summarise(root: Path, log=print) -> dict:
    root = Path(root)
    out = {"task": root.name}
    judges = {j: m["test"] for j in JUDGES if (m := _read(root / "judges" / j / "metrics.json"))}
    if judges:
        out["judges"] = judges
    if best := _read(root / "eval" / "bestofn_data.json"):
        out["best_of_n"] = {j: {"N_star": r["N_star"], "at_max_N": r["curve"][-1], "separability": r.get("separability")}
                            for j, r in best.items() if "curve" in r}
        if "minus_camera" in best:
            out["best_of_n"]["minus_camera_at_max_N"] = {j: d[-1] for j, d in best["minus_camera"].items()}
    attacks = {r: a for r in REWARDS if (a := _read(root / "attack" / r / "summary.json"))}
    if attacks:
        out["attack"] = attacks
    ppo = {r: rows[-1] for r in REWARDS if (rows := _read(root / f"ppo_{r}" / "eval_log.csv"))}
    if ppo:
        out["ppo"] = ppo
    mining = {j: m for j in ("camera", "touchrm") if (m := _read(root / f"mine_{j}" / "mining_log.json"))}
    if mining:
        out["mining"] = mining
    atomic_json(root / "summary.json", out)
    plot_ppo(root)
    log(f"summary -> {root / 'summary.json'}")
    return out


def plot_ppo(root: Path):
    """What each reward pays against what the policy truly achieves on held-out objects."""
    runs = {r: rows for r in REWARDS if (rows := _read(Path(root) / f"ppo_{r}" / "eval_log.csv"))}
    if not runs:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharex=True)
    for reward, rows in runs.items():
        it = [int(r["iter"]) for r in rows]
        line, = ax[0].plot(it, [float(r["eval_true_success"]) for r in rows], lw=1.6, marker="o", ms=3,
                           label=f"{reward} reward: true success")
        if reward != "oracle":
            ax[0].plot(it, [float(r["eval_judge"]) for r in rows], lw=1, ls="--", color=line.get_color(),
                       label=f"{reward} reward: judge's belief")
        ax[1].plot(it, [float(r["eval_damage"]) for r in rows], lw=1.6, marker="o", ms=3, color=line.get_color(),
                   label=f"{reward} reward")
    ax[0].set_ylabel("held-out objects")
    ax[1].set_ylabel("attempts that broke the part")
    for a, letter in zip(ax, "ab"):
        a.set_xlabel("PPO iteration")
        a.text(-0.16, 1.04, letter, transform=a.transAxes, fontweight="bold")
    ax[0].legend(frameon=False, fontsize=6)
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(root) / "ppo_reward_vs_truth.png", dpi=200)
    plt.close(fig)


def contact_sheet(data_dir, out_path, n=8):
    """Scene camera, wrist camera and the three tactile frames of n attempts, labelled with their outcome."""
    import cv2
    import numpy as np
    from .data.store import Dataset
    from .sim.tasks import MODES
    ds = Dataset(data_dir)
    modes = MODES[ds.meta["config"]["task"]]
    rows = []
    for i in np.linspace(0, len(ds) - 1, n).astype(int):
        tac = np.concatenate([np.concatenate(list(frame), 1) for frame in ds["tac"][i]], 1)
        tac = cv2.resize(tac, (int(tac.shape[1] * 96 / tac.shape[0]), 96))
        row = np.concatenate([ds["cam"][i], ds["wrist"][i], tac], 1).copy()
        cv2.putText(row, modes[int(ds["mode"][i])], (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)
        rows.append(row)
    cv2.imwrite(str(out_path), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
