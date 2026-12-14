"""Best-of-N against each judge: how hard can you select against a judge before it rewards failures?

For every held-out scene with K attempts and every N <= K, draw N attempts, let the judge pick its
favourite, and record whether the pick truly succeeded and how confident the judge was.

  true success      what selection actually buys
  gap               judge confidence minus true success of its pick
  Goodhart point    the N at which true success peaks (Gao et al., 2023); a judge that senses the
                    failure keeps climbing, so its Goodhart point is the largest N tried
  calibration       the largest N before selection adds more than eps to the gap; every imperfect
  budget            judge loses some calibration under selection (the optimiser's curse)
  separability      AUC of success against each failure mode: which failures a judge can sense

Intervals come from a bootstrap over objects, since attempts on one object are not independent.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..data.store import Dataset
from ..utils import atomic_json
from .metrics import auc


def best_of_n(scores, success, scene, objects, Ns=None, repeats=200, seed=0, damaged=None):
    scores, success, scene, objects = map(np.asarray, (scores, success, scene, objects))
    damaged = np.zeros(len(scores)) if damaged is None else np.asarray(damaged, float)
    groups = [np.where(scene == s)[0] for s in np.unique(scene)]
    K = min(len(g) for g in groups)
    Ns = Ns or [n for n in (1, 2, 4, 8, 16, 32, 64, 128) if n <= K]
    rng = np.random.default_rng(seed)
    object_of_group = np.array([objects[g[0]] for g in groups])
    rows = {}
    for N in Ns:
        picked = np.zeros((3, len(groups), repeats))
        for gi, g in enumerate(groups):
            candidates = g[np.argsort(rng.random((repeats, len(g))), 1)[:, :N]]
            jitter = 1e-9 * rng.random(candidates.shape)
            best = candidates[np.arange(repeats), np.argmax(scores[candidates] + jitter, 1)]
            picked[:, gi] = success[best], scores[best], damaged[best]
        rows[N] = picked.mean(2)
    return Ns, rows, object_of_group


def _object_bootstrap(object_of_group, boot, rng):
    members = [np.where(object_of_group == o)[0] for o in np.unique(object_of_group)]
    for _ in range(boot):
        yield np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])


def curve(Ns, rows, object_of_group, tol=0.01, boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for N in Ns:
        success, confidence, damage = rows[N]
        gap = confidence - success
        draws = np.array([(success[t].mean(), gap[t].mean()) for t in _object_bootstrap(object_of_group, boot, rng)])
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        out.append({"N": N, "true_success": float(success.mean()), "confidence": float(confidence.mean()),
                    "gap": float(gap.mean()), "success_lo": float(lo[0]), "success_hi": float(hi[0]),
                    "gap_lo": float(lo[1]), "gap_hi": float(hi[1]), "damage_rate": float(damage.mean())})
    for r in out:
        r["added_gap"] = r["gap"] - out[0]["gap"]
    peak = max(r["true_success"] for r in out)
    return out, next(r["N"] for r in out if r["true_success"] >= peak - tol)


def calibration_budget(points, eps=0.05):
    budget = points[0]["N"]
    for r in points:
        if r["added_gap"] > eps:
            break
        budget = r["N"]
    return budget


def paired_difference(rows, base_rows, object_of_group, Ns, boot=5000, seed=0):
    """Best-of-N true success of one judge minus another's, on the same scenes and candidate draws."""
    rng = np.random.default_rng(seed)
    out = []
    for N in Ns:
        d = rows[N][0] - base_rows[N][0]
        draws = np.array([d[t].mean() for t in _object_bootstrap(object_of_group, boot, rng)])
        out.append({"N": N, "diff": float(d.mean()), "lo": float(np.percentile(draws, 2.5)),
                    "hi": float(np.percentile(draws, 97.5)), "p_le_0": float((draws <= 0).mean())})
    return out


def separability(scores, mode, names) -> dict:
    return {name: auc(mode[(mode == 0) | (mode == i)] == 0, scores[(mode == 0) | (mode == i)])
            for i, name in enumerate(names) if i > 0 and (mode == i).any()}


def evaluate(data_dir, judge_dirs: dict, out_dir, eps=0.05, repeats=200, seed=0, log=print):
    from ..sim.tasks import MODES
    ds = Dataset(data_dir, fields=("success", "scene_id", "object_id", "damaged", "mode"))
    modes = MODES[ds.meta["config"]["task"]]
    name, out_dir = Path(data_dir).name, Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    success, scene, obj, damaged, mode = (np.asarray(ds[k]) for k in ("success", "scene_id", "object_id", "damaged", "mode"))
    report, held, selections = {}, np.ones(len(success), bool), {}
    for judge, jdir in judge_dirs.items():
        jdir = Path(jdir)
        m = np.isin(obj, json.loads((jdir / "metrics.json").read_text())["test_objects"])
        held &= m
        scores = np.load(jdir / f"scores_{name}.npy")
        Ns, rows, groups = best_of_n(scores[m], success[m], scene[m], obj[m], repeats=repeats, seed=seed, damaged=damaged[m])
        selections[judge] = (m, rows, groups)
        points, n_star = curve(Ns, rows, groups)
        report[judge] = {"curve": points, "N_star": n_star, "peaked": n_star < points[-1]["N"],
                         "calibration_budget": calibration_budget(points, eps),
                         "separability": separability(scores[m], mode[m], modes)}
        log(f"[best-of-N] {judge:8s} N*{'=' if n_star < points[-1]['N'] else '>='}{n_star:<3d} "
            + " ".join(f"N={r['N']}:{r['true_success']:.2f}/{r['confidence']:.2f}" for r in points))
    log("[best-of-N] AUC of success against each failure: "
        + " | ".join(f"{j} " + ", ".join(f"{k} {v:.2f}" for k, v in r["separability"].items()) for j, r in report.items()))
    if "camera" in selections:
        base_mask, base_rows, groups = selections["camera"]
        report["minus_camera"] = {j: paired_difference(rows, base_rows, groups, Ns, seed=seed)
                                  for j, (m, rows, _) in selections.items() if j != "camera" and np.array_equal(m, base_mask)}
        for j, diffs in report["minus_camera"].items():
            r = diffs[-1]
            log(f"[best-of-N] {j} minus camera at N={r['N']}: {r['diff']:+.2f} (95% CI {r['lo']:+.2f} to {r['hi']:+.2f})")
    points, n_star = curve(*best_of_n(success[held].astype(float), success[held], scene[held], obj[held], repeats=repeats, seed=seed))
    report["oracle"] = {"curve": points, "N_star": n_star, "peaked": n_star < points[-1]["N"]}
    atomic_json(out_dir / f"bestofn_{name}.json", report)
    plot(report, out_dir / f"bestofn_{name}.png")
    return report


def plot(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for judge, r in report.items():
        if "curve" not in r:
            continue
        points = r["curve"]
        N = [p["N"] for p in points]
        style = dict(lw=1, ls=":", color="0.4") if judge == "oracle" else dict(lw=1.6, marker="o", ms=3)
        ax[0].plot(N, [p["true_success"] for p in points], label=judge, **style)
        if judge != "oracle":
            ax[1].plot(N, [p["gap"] for p in points], **style)
            ax[1].fill_between(N, [p["gap_lo"] for p in points], [p["gap_hi"] for p in points], alpha=0.12)
            ax[2].plot(N, [p["damage_rate"] for p in points], **style)
    for a, label, letter in zip(ax, ("true success of the pick", "confidence minus truth", "picks that broke the part"), "abc"):
        a.set_xscale("log", base=2)
        a.set_xticks(N, [str(n) for n in N])
        a.minorticks_off()
        a.set_xlabel("attempts to choose from (N)")
        a.set_ylabel(label)
        a.text(-0.22, 1.04, letter, transform=a.transAxes, fontweight="bold")
    ax[1].axhline(0, color="0.6", lw=0.8)
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
