"""Per-process simulation state for worker pools: each process loads the FOTS renderer once."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

_fots = None


def init(fots_root: str = ""):
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    global _fots
    from .tactile import DEFAULT_FOTS, FOTSRenderer
    _fots = FOTSRenderer(Path(fots_root) if fots_root else DEFAULT_FOTS)


def renderer():
    return _fots


def simulate(task, object_id, scene_id, seed, actions, render=True, noise=1.0, **rig_options) -> list[dict]:
    """Every action as one attempt on one scene, with the scene's identity attached to each record."""
    from .tasks import make_rig
    rig = make_rig(task, object_id, scene_id, seed, fots=_fots, render=render, noise=noise, **rig_options)
    obs = rig.scene.policy_obs()
    records = []
    for k, u in enumerate(actions):
        r = rig.attempt(u)
        r.update(obs=obs, scene_id=np.int32(scene_id), object_id=np.int32(object_id), attempt=np.int16(k))
        records.append(r)
    rig.close()
    return records
