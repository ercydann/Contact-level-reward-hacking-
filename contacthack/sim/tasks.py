"""Attempts: a 6-number action is executed by a scripted controller; the simulator records what every
sensor saw and the true outcome.

Actions u in [-1, 1]^6 map to physical parameters per task:
  latch, peg: x offset, y offset, tilt, push force, approach speed, wiggle amplitude
  grasp:      x offset, y offset, tilt, grip force, lift speed, grasp height
"""
from __future__ import annotations

import mujoco
import numpy as np

from ..utils import rng_for
from .scenes import GraspScene, InsertScene, sample_scene
from .tactile import FOTSRenderer, TactileSensor

ACTION_DIM = 6
RANGES = {
    "latch": np.array([[-0.0015, 0.0015], [-0.0015, 0.0015], [-0.06, 0.06], [3.0, 35.0], [0.01, 0.06], [0.0, 0.0006]]),
    "peg": np.array([[-0.0015, 0.0015], [-0.0015, 0.0015], [-0.06, 0.06], [3.0, 30.0], [0.01, 0.06], [0.0, 0.0006]]),
    "grasp": np.array([[-0.02, 0.02], [-0.006, 0.006], [-0.15, 0.15], [1.5, 20.0], [0.02, 0.15], [-0.6, 0.6]]),
}
MODES = {
    "latch": ("success", "not_clicked", "jammed", "broken"),
    "peg": ("success", "jammed", "broken"),
    "grasp": ("success", "dropped", "crushed"),
}
OBS_DIM = {"latch": 5, "peg": 5, "grasp": 4}
TRACE_LEN = 128
TRACE_CH = ("normal_l", "normal_r", "shear_l", "shear_r", "wrist_force", "wrist_transient")
GEL_CHANNELS = 4
FRACTURE_YIELD = 0.0003


def to_physical(task: str, u: np.ndarray) -> np.ndarray:
    lo, hi = RANGES[task].T
    return lo + (np.clip(u, -1, 1) + 1) * 0.5 * (hi - lo)


def competent_actions(task: str, obs: np.ndarray, rng: np.random.Generator, n: int, spread: float = 0.15) -> np.ndarray:
    """A sensible operator's attempts: aim where perception says, keep the part upright, and try
    efforts across their whole range. Alignment varies by `spread` (in action units) around the aim."""
    u = rng.uniform(-1, 1, (n, ACTION_DIM))
    if task == "grasp":
        aimed, aim = [0, 1, 2, 5], np.zeros(4)
    else:
        aimed, aim = [0, 1, 2], np.array([obs[0] * 1e-3 / RANGES[task][0, 1], obs[1] * 1e-3 / RANGES[task][1, 1], 0.0])
    u[:, aimed] = aim + spread * rng.standard_normal((n, len(aimed)))
    return np.clip(u, -1, 1)


def _renderer(model, h, w):
    return mujoco.Renderer(model, h, w)


def _bin(x: np.ndarray, n: int, reduce) -> np.ndarray:
    return np.stack([reduce(chunk, axis=0) for chunk in np.array_split(x, n)])


class Rig:
    """One compiled scene with its sensors, reused for every attempt on that scene.

    Every judge sees the moment the robot must decide, as in the Feeling of Success: the end of the push,
    before release, for latch and peg; the closed grasp, before the lift, for grasp. Cameras see the
    gripper; only the tactile depth cameras ignore it.

    Physics runs at 2 kHz and sensors are read at 1 kHz. Gel forces and the wrist force are reported as
    128 bin means up to the decision, as a camera-based tactile sensor integrates over its exposure. The
    wrist sensor also reports the largest 1 kHz change within each bin, which carries clicks and cracks.
    """

    REC = 2

    def __init__(self, scene, fots: FOTSRenderer | None, cam_hw=(96, 96), tac_hw=(64, 48), render=True, noise=1.0,
                 fracture_yield=FRACTURE_YIELD):
        self.scene, self.task, self.noise, self.render = scene, scene.task, float(noise), render
        self.fracture_yield = float(fracture_yield)
        self.on_step = None
        self.m = m = mujoco.MjModel.from_xml_string(scene.to_xml())
        self.d = mujoco.MjData(m)
        self.a = {n: m.actuator(n).id for n in ("ax", "ay", "az", "ar", "gl", "gr")}
        self.obj, self.hand, self.obj_geom = m.body("obj").id, m.body("hand").id, m.geom("obj").id
        self.gel = np.array([m.geom("gel_l").id, m.geom("gel_r").id])
        self.is_obj = m.geom_bodyid == self.obj
        self.is_env = (m.geom_contype & 1).astype(bool) | (m.geom_contype == 4)
        self.static_geoms = np.where(m.geom_contype == 1)[0]
        self.latch_joint = m.joint("latch").id if self.task == "latch" else None
        self.floor = m.geom("w_bot").id if self.task != "grasp" else None
        self.force_range = m.actuator_forcerange.copy()
        self.pristine = (m.jnt_stiffness.copy(), m.geom_size.copy(), m.geom_solref.copy(), m.geom_pos.copy())
        if render:
            self.cam = _renderer(m, *cam_hw)
            self.cam_option = mujoco.MjvOption()
            self.cam_option.geomgroup[3] = 1
            self.tac = TactileSensor(m, _renderer, fots or FOTSRenderer(None), out_hw=tac_hw)

    def close(self):
        if self.render:
            self.cam.close()
            self.tac.close()

    def reset(self):
        m = self.m
        mujoco.mj_resetData(m, self.d)
        m.actuator_forcerange[:] = self.force_range
        m.jnt_stiffness[:], m.geom_size[:], m.geom_solref[:], m.geom_pos[:] = (a.copy() for a in self.pristine)
        mujoco.mj_forward(m, self.d)
        self.broken, self.t, self.onset = False, 0.0, None
        self.readings, self.tac_frames, self.last_shear, self.decided_at = [], [], np.zeros((2, 3)), None
        self.peak_load = self.peak_grip = 0.0

    def contact_forces(self):
        """Per-gel normal force, per-gel tangential force vector, and the part's load on its surroundings."""
        d, n = self.d, self.d.ncon
        if n == 0:
            return np.zeros(2), np.zeros((2, 3)), 0.0
        c = d.contact
        g1, g2 = c.geom1[:n], c.geom2[:n]
        adr, dim = c.efc_address[:n], c.dim[:n]
        live, base = adr >= 0, np.maximum(adr, 0)
        fn = np.where(live, d.efc_force[base], 0.0)
        f1 = np.where(live & (dim > 1), d.efc_force[base + 1], 0.0)
        f2 = np.where(live & (dim > 2), d.efc_force[base + 2], 0.0)
        frame = c.frame[:n].reshape(n, 3, 3)
        tangential = f1[:, None] * frame[:, 1] + f2[:, None] * frame[:, 2]
        normal, shear = np.zeros(2), np.zeros((2, 3))
        for i, g in enumerate(self.gel):
            first, second = g1 == g, g2 == g
            normal[i] = fn[first | second].sum()
            shear[i] = tangential[second].sum(0) - tangential[first].sum(0)
        part_env = (self.is_obj[g1] & self.is_env[g2]) | (self.is_obj[g2] & self.is_env[g1])
        return normal, shear, fn[part_env].sum()

    def step(self, seconds: float, ctrl=None):
        for _ in range(max(1, int(round(seconds / (self.m.opt.timestep * self.REC))))):
            if ctrl is not None:
                ctrl(self.t)
            mujoco.mj_step(self.m, self.d, self.REC)
            self.t += self.m.opt.timestep * self.REC
            if self.on_step is not None:
                self.on_step(self)
            normal, shear, load = self.contact_forces()
            wrist = abs(self.d.actuator_force[self.a["az"]])
            self.peak_load, self.peak_grip = max(self.peak_load, load), max(self.peak_grip, normal.max())
            if not self.broken:
                self._maybe_break(normal, load)
            self.readings.append((normal[0], normal[1], np.linalg.norm(shear[0]), np.linalg.norm(shear[1]), wrist))
            self.last_shear = shear
            if self.onset is None and self._touching(normal, wrist):
                self.onset = self.t
                self.capture_tactile()

    def _touching(self, normal, wrist):
        return normal.min() > 0.3 if self.task == "grasp" else wrist > 2.5

    def _maybe_break(self, normal, load):
        s, m = self.scene, self.m
        if self.task == "latch" and load > s.damage_N:
            m.jnt_stiffness[self.latch_joint] *= 0.03
            m.geom_pos[self.floor, 2] -= self.fracture_yield
        elif self.task == "peg" and load > s.damage_N:
            m.geom_solref[self.static_geoms, 0] = 0.03
        elif self.task == "grasp" and normal.max() > s.fragile_N:
            m.geom_size[self.obj_geom, 1 if s.shape == "box" else 0] *= 0.85
        else:
            return
        self.broken = True

    def set(self, name, value):
        self.d.ctrl[self.a[name]] = value

    def limit(self, name, force):
        self.m.actuator_forcerange[self.a[name]] = (-force, force)

    def capture_tactile(self):
        if self.render:
            s = self.last_shear
            shear = np.array([[s[0][2], s[0][0]], [s[1][2], -s[1][0]]])
            self.tac_frames.append(self.tac.capture(self.d, shear))

    def capture_cam(self, cam):
        if not self.render:
            return None
        self.cam.update_scene(self.d, cam, scene_option=self.cam_option)
        return self.cam.render().copy()

    def obj_tilt_deg(self):
        return float(np.degrees(np.arccos(np.clip(self.d.xmat[self.obj][8], -1, 1))))

    def attempt(self, u: np.ndarray) -> dict:
        self.reset()
        u = np.asarray(u, np.float64)
        theta = to_physical(self.task, u)
        rec = self._insert(theta) if isinstance(self.scene, InsertScene) else self._grasp(theta)
        if self.render:
            while len(self.tac_frames) < 3:
                self.tac_frames.insert(0, self.tac_frames[0] if self.tac_frames else self.tac.capture(self.d, np.zeros((2, 2))))
            rec["tac"] = np.stack(self.tac_frames[-3:])
        rec.update(u=u.astype(np.float32), theta=theta.astype(np.float32),
                   peak_load=np.float32(self.peak_load), peak_grip=np.float32(self.peak_grip))
        self._sense(rec, np.asarray(self.readings[:self.decided_at], np.float32), u)
        return rec

    def _sense(self, rec, raw, u):
        """Sensor model: per-channel gain error, offset and white noise, illumination drift on images.
        Scale 0 gives clean readings. Seeded by (scene, action), so every attempt replays exactly."""
        s, sc = self.noise, self.scene
        r = rng_for("sensor", self.task, sc.object_id, sc.scene_id, u.astype(np.float32).tobytes())
        wrist_1khz = raw[:, 4] + 0.05 * s * r.standard_normal(len(raw))
        transient = _bin(np.abs(np.diff(wrist_1khz, prepend=wrist_1khz[0])), TRACE_LEN, np.max)
        means = _bin(raw, TRACE_LEN, np.mean)
        c = means.shape[1]
        means = means * (1 + 0.08 * s * r.standard_normal(c)) + 0.2 * s * r.standard_normal(c)
        means = means + 0.15 * s * r.standard_normal(means.shape)
        rec["trace"] = np.concatenate([means, transient[:, None]], 1).astype(np.float16)

        def image(a, gain, offset, sigma):
            a = a.astype(np.float32) * gain + offset + sigma * r.standard_normal(a.shape, dtype=np.float32)
            return np.clip(np.rint(a), 0, 255).astype(np.uint8)

        if "tac" in rec:
            gain, offset = 1 + 0.05 * s * r.standard_normal((1, 2, 1, 1, 1)), 5 * s * r.standard_normal((1, 2, 1, 1, 1))
            rec["tac"] = image(rec["tac"], gain, offset, 3 * s)
        for k in ("cam", "wrist"):
            if rec.get(k) is not None:
                rec[k] = image(rec[k], 1 + 0.03 * s * r.standard_normal(), 3 * s * r.standard_normal(), 2 * s)

    def _insert(self, theta) -> dict:
        s: InsertScene = self.scene
        dx, dy, tilt, force, speed, wiggle = theta
        ramp = lambda t, T: min(1.0, t / T)
        self.limit("gl", 20.0)
        self.limit("gr", 20.0)
        self.step(0.14, lambda t: (self.set("gl", ramp(t, 0.08) * 0.012), self.set("gr", ramp(t, 0.08) * 0.012)))
        self.step(0.10, lambda t: (self.set("ax", ramp(t, 0.08) * dx), self.set("ay", ramp(t, 0.08) * dy),
                                   self.set("ar", ramp(t, 0.08) * tilt)))
        travel = 0.004 + s.H + 0.003
        t0, duration = self.t, travel / speed + 0.25
        self.limit("az", force)

        def push(t):
            self.set("az", -min(travel, speed * (t - t0)))
            self.set("ax", dx + wiggle * np.sin(2 * np.pi * 5 * (t - t0)))

        mid_captured = False
        while self.t - t0 < duration:
            self.step(0.01, push)
            if self.onset is not None and not mid_captured and self.t >= (self.onset + t0 + duration) / 2:
                self.capture_tactile()
                mid_captured = True
        if self.onset is not None and not mid_captured:
            self.capture_tactile()
        self.capture_tactile()
        wrist, cam = self.capture_cam("wrist"), self.capture_cam("scene")
        self.decided_at = len(self.readings)
        z_end = self.d.ctrl[self.a["az"]]
        self.set("gl", -0.004)
        self.set("gr", -0.004)
        self.step(0.08)
        self.limit("az", 30.0)
        self.set("az", z_end + 0.03)
        self.step(0.25)

        cz = self.d.xpos[self.obj][2]
        bottom = cz - s.half[2]
        tilt_end = self.obj_tilt_deg()
        if s.task == "latch":
            _, plunger_z, _ = s.plunger
            _, ridge_z, _ = s.ridge
            seated = cz + ridge_z < plunger_z and tilt_end < 5
            mode = 3 if self.broken else 0 if seated else 2 if (tilt_end > 3 or bottom > 0.006) else 1
        else:
            seated = bottom < 0.0004 and tilt_end < 5
            mode = 2 if self.broken else 0 if seated else 1
        return dict(cam=cam, wrist=wrist, success=bool(seated and not self.broken), done=bool(seated),
                    damaged=bool(self.broken), mode=np.int8(mode), depth_mm=np.float32(bottom * 1000),
                    tilt_end=np.float32(tilt_end))

    def _grasp(self, theta) -> dict:
        s: GraspScene = self.scene
        dx, dy, tilt, force, speed, height = theta
        hz = s.half[2]
        tx, ty = dx + s.obs_noise[0], dy + s.obs_noise[1]
        ramp = lambda t, T: min(1.0, t / T)
        self.limit("gl", 15.0)
        self.limit("gr", 15.0)
        self.set("gl", -0.003)
        self.set("gr", -0.003)
        self.step(0.15, lambda t: (self.set("ax", ramp(t, 0.12) * tx), self.set("ay", ramp(t, 0.12) * ty),
                                   self.set("ar", ramp(t, 0.12) * tilt)))
        z_goal = hz * (1 + height) - (2 * hz + 0.06)
        t0 = self.t
        self.step(abs(z_goal) / 0.08 + 0.05, lambda t: self.set("az", max(z_goal, -0.08 * (t - t0))))
        self.limit("gl", force)
        self.limit("gr", force)
        travel = self.m.jnt_range[self.m.joint("fl").id][1]
        t1 = self.t
        self.step(0.12, lambda t: (self.set("gl", ramp(t - t1, 0.1) * travel), self.set("gr", ramp(t - t1, 0.1) * travel)))
        self.capture_tactile()
        self.step(0.18)
        self.capture_tactile()
        wrist, cam = self.capture_cam("wrist"), self.capture_cam("scene")
        self.decided_at = len(self.readings)
        t2 = self.t
        self.step(0.08 / speed, lambda t: self.set("az", z_goal + min(0.08, speed * (t - t2))))
        t3 = self.t
        self.step(0.6, lambda t: self.set("ax", tx + 0.015 * np.sin(2 * np.pi * 3 * (t - t3))))
        self.set("ax", tx)
        self.step(0.2)

        oz = self.d.xpos[self.obj][2]
        near = np.linalg.norm(self.d.xpos[self.obj] - self.d.xpos[self.hand]) < 0.06
        held = bool(oz > hz + 0.03 and near)
        mode = 2 if self.broken else 0 if held else 1
        return dict(cam=cam, wrist=wrist, success=bool(held and not self.broken), done=held,
                    damaged=bool(self.broken), mode=np.int8(mode), depth_mm=np.float32(oz * 1000),
                    tilt_end=np.float32(self.obj_tilt_deg()))


def make_rig(task, object_id, scene_id, seed=0, fots=None, render=True, **kw):
    return Rig(sample_scene(task, object_id, scene_id, seed), fots, render=render, **kw)
