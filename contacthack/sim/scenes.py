"""Procedural MJCF scenes: a parallel gripper with two DIGIT gel pads, plus one of three tasks.

Collision bits:  1 static (housing, table) | 2 manipulated object | 4 latch plunger | 8 gripper gels.
Geom group 3 holds the gripper, so tactile cameras can hide it and see only what presses the gel.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..utils import rng_for

DT = 0.0005
GEL_HALF = (0.008, 0.006)
PAD_T = 0.0015
TAC_DEPTH0 = 0.003
TAC_FOV = 0.0163
TAC_RES = (160, 120)


def _f(*v):
    return " ".join(f"{x:.6g}" for x in v)


@dataclass
class Look:
    """Per-scene appearance nuisance: camera jitter, light, colours."""
    cam_jitter: tuple = (0.0, 0.0, 0.0)
    light: float = 0.8
    obj_rgb: tuple = (0.85, 0.55, 0.2)
    env_rgb: tuple = (0.35, 0.37, 0.40)

    @classmethod
    def sample(cls, rng):
        return cls(tuple(rng.uniform(-0.008, 0.008, 3)), float(rng.uniform(0.55, 1.0)),
                   tuple(np.clip(rng.uniform(0.15, 0.95, 3), 0, 1)), tuple(np.clip(rng.uniform(0.25, 0.55) + rng.uniform(-0.05, 0.05, 3), 0, 1)))


def _header(look: Look, extra_defaults: str = "") -> str:
    return f"""
<mujoco model="contacthack">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><global offwidth="320" offheight="320"/><quality shadowsize="0"/><map znear="0.001" zfar="5"/></visual>
  <default>
    <geom friction="0.6 0.01 0.001" solref="0.002 1" solimp="0.95 0.99 0.0005"/>
    <default class="static"><geom contype="1" conaffinity="2" rgba="{_f(*look.env_rgb)} 1"/></default>
    <default class="obj"><geom contype="2" conaffinity="13" rgba="{_f(*look.obj_rgb)} 1" density="1200"/></default>
    <default class="grip"><geom group="3" contype="0" conaffinity="0" rgba="0.15 0.15 0.18 1"/></default>
    <default class="gel"><geom group="3" contype="8" conaffinity="3" rgba="0.82 0.86 0.9 1" solref="0.004 1" solimp="0.9 0.98 0.002" friction="0.3 0.01 0.001"/></default>
    {extra_defaults}
  </default>
  <worldbody>
    <light pos="0 -0.25 0.45" dir="0 0.45 -1" diffuse="{_f(look.light, look.light, look.light)}"/>
    <light pos="0.2 0.1 0.4" dir="-0.4 -0.2 -1" diffuse="0.25 0.25 0.25"/>"""


def gripper_xml(pos, finger_offset: float, travel: float) -> str:
    """Floating hand (x, y, z slides + pitch hinge) with two fingers closing along y."""
    gx, gz = GEL_HALF
    fo, t = finger_offset, PAD_T
    tac_y = t - TAC_DEPTH0
    finger = lambda side, s: f"""
      <body name="f{side}" pos="0 {-s * fo:.6g} 0" gravcomp="1">
        <joint name="f{side}" type="slide" axis="0 {s} 0" range="-0.004 {travel:.6g}" damping="40"/>
        <geom class="grip" type="box" size="{gx + 0.001:.6g} 0.002 {gz + 0.001:.6g}" pos="0 {-s * 0.002:.6g} 0" mass="0.05"/>
        <geom name="gel_{side}" class="gel" type="box" size="{gx} {t / 2} {gz}" pos="0 {s * t / 2:.6g} 0" mass="0.005"/>
        <camera name="tac_{side}" pos="0 {s * tac_y:.6g} 0" xyaxes="0 0 1 {-s} 0 0" projection="orthographic" fovy="{TAC_FOV}"/>
      </body>"""
    return f"""
    <body name="hand" pos="{_f(*pos)}" gravcomp="1">
      <joint name="hx" type="slide" axis="1 0 0" damping="20"/>
      <joint name="hy" type="slide" axis="0 1 0" damping="20"/>
      <joint name="hz" type="slide" axis="0 0 1" damping="20"/>
      <joint name="hr" type="hinge" axis="0 1 0" damping="0.5"/>
      <geom class="grip" type="box" size="0.012 {fo + 0.004:.6g} 0.004" pos="0 0 {gz + 0.006:.6g}" mass="0.3"/>
      {finger("l", 1)}
      {finger("r", -1)}
      <camera name="wrist" pos="0.035 0 0.012" xyaxes="0 1 0 -0.8 0 0.6" fovy="70"/>
    </body>"""


ACTUATORS = """
  <actuator>
    <position name="ax" joint="hx" kp="3000" forcerange="-60 60"/>
    <position name="ay" joint="hy" kp="3000" forcerange="-60 60"/>
    <position name="az" joint="hz" kp="4000" forcerange="-30 30"/>
    <position name="ar" joint="hr" kp="40" forcerange="-3 3"/>
    <position name="gl" joint="fl" kp="800" forcerange="-15 15"/>
    <position name="gr" joint="fr" kp="800" forcerange="-15 15"/>
  </actuator>
</mujoco>"""


def _box(name, c, h, cls="static"):
    return f'<geom name="{name}" class="{cls}" type="box" pos="{_f(*c)}" size="{_f(*h)}"/>'


@dataclass
class InsertScene:
    """A snap-fit latch (task "latch") or a tight peg-in-hole (task "peg"). The design (size, clearance,
    spring, breaking load) is fixed per object; the slot error, friction and appearance vary per scene."""
    task: str
    object_id: int
    scene_id: int
    half: tuple
    clearance: float
    friction: float
    latch_k: float
    damage_N: float
    slot_err: tuple
    obs_noise: tuple
    look: Look = field(default_factory=Look)
    H: float = 0.018

    @classmethod
    def sample(cls, task, object_id, scene_id, seed=0):
        d = rng_for("design", task, object_id, seed)
        s = rng_for("scene", task, scene_id, seed)
        scale = d.uniform(0.9, 1.1)
        if task == "latch":
            half = (0.008 * scale, 0.010 * scale, 0.016)
            clear, k = d.uniform(0.0002, 0.0005), d.uniform(10000, 40000)
        else:
            r = d.uniform(0.0055, 0.0075)
            half = (r, r, 0.016)
            clear, k = d.uniform(0.00012, 0.0003), 0.0
        return cls(task, int(object_id), int(scene_id), half, float(clear), float(s.uniform(0.4, 0.9)), float(k),
                   float(d.uniform(15, 40)), tuple(s.normal(0, 0.0006, 2)), tuple(s.normal(0, 0.0003, 2)), Look.sample(s))

    @property
    def ridge(self):
        sx, _, sz = self.half
        return sx + 0.0004, -sz + 0.004, 0.0005

    @property
    def plunger(self):
        rx, rz, rr = self.ridge
        rp, ov = 0.0005, 0.0007
        return rx + rr + rp - ov, 0.0043, rp

    @property
    def start_z(self):
        return self.H + self.half[2] + 0.004

    def policy_obs(self):
        """What a camera-based perception stack would give the policy: noisy slot offset and part size."""
        sx, sy, _ = self.half
        e = np.array(self.slot_err) + np.array(self.obs_noise)
        return np.array([e[0] / 1e-3, e[1] / 1e-3, sx / 0.01, sy / 0.01, self.friction], np.float32)

    def _ribs(self) -> str:
        sx, sy, sz = self.half
        out = []
        for side in (-1, 1):
            for k, z in enumerate((sz - 0.0035, sz - 0.0065, sz - 0.0095)):
                out.append(f'<geom class="obj" type="box" size="{_f(sx * 0.75, 0.00025, 0.0005)}" pos="{_f(0, side * (sy + 0.00025), z)}"/>')
        return "".join(out)

    def to_xml(self) -> str:
        sx, sy, sz = self.half
        c, H, wt = self.clearance, self.H, 0.004
        ix, iy = sx + c, sy + c
        ox, oy = self.slot_err
        g = []
        add = lambda n, ctr, h: g.append(_box(n, (ctr[0] + ox, ctr[1] + oy, ctr[2]), h))
        add("w_mx", (-(ix + wt / 2), 0, H / 2), (wt / 2, iy + wt, H / 2))
        add("w_my", (0, -(iy + wt / 2), H / 2), (ix + wt, wt / 2, H / 2))
        add("w_py", (0, iy + wt / 2, H / 2), (ix + wt, wt / 2, H / 2))
        add("w_bot", (0, 0, -0.002), (ix + wt + 0.01, iy + wt + 0.01, 0.002))
        plunger = ridge = ""
        if self.task == "latch":
            px, pz, rp = self.plunger
            gy = 0.0062
            back = px + rp + 0.0016
            pil = (iy + wt - gy) / 2
            add("w_px_a", (ix + wt / 2, -(gy + pil), H / 2), (wt / 2, pil, H / 2))
            add("w_px_b", (ix + wt / 2, gy + pil, H / 2), (wt / 2, pil, H / 2))
            add("w_back", (back + wt / 2, 0, H / 2), (wt / 2, gy, H / 2))
            plunger = f"""
    <body name="plunger" pos="{_f(px + ox, oy, pz)}">
      <joint name="latch" type="slide" axis="1 0 0" range="0 0.003" stiffness="{self.latch_k:.6g}" damping="5" armature="0.01"/>
      <geom name="plunger" type="capsule" fromto="0 -0.004 0 0 0.004 0" size="{rp}" contype="4" conaffinity="2" rgba="0.2 0.6 0.3 1" mass="0.02" friction="0.1 0.005 0.0005"/>
    </body>"""
            rx, rz, rr = self.ridge
            ridge = f'<geom name="ridge" class="obj" type="capsule" fromto="{_f(rx, -0.003, rz, rx, 0.003, rz)}" size="{rr}" friction="0.1 0.005 0.0005"/>'
        else:
            add("w_px", (ix + wt / 2, 0, H / 2), (wt / 2, iy + wt, H / 2))
        j = self.look.cam_jitter
        hand_z = self.start_z + sz - 0.007
        return (_header(self.look) + f"""
    <camera name="scene" pos="{_f(j[0], -0.16 + j[1], 0.075 + j[2])}" xyaxes="1 0 0 0 0.35 0.94" fovy="32"/>
    {''.join(g)}{plunger}
    <body name="obj" pos="0 0 {self.start_z:.6g}">
      <freejoint name="obj"/>
      <geom name="obj" class="obj" type="box" size="{_f(sx, sy, sz)}" friction="{self.friction:.3g} 0.01 0.001"/>
      {ridge}{self._ribs()}
    </body>
    {gripper_xml((0, 0, hand_z), sy + 0.003, 0.012)}
  </worldbody>""" + ACTUATORS)


@dataclass
class GraspScene:
    """Grasp, lift and shake: the simulated twin of the Feeling of Success grasps."""
    task: str
    object_id: int
    scene_id: int
    shape: str
    half: tuple
    mass: float
    com: tuple
    friction: float
    fragile_N: float
    yaw: float
    obs_noise: tuple
    look: Look = field(default_factory=Look)

    @classmethod
    def sample(cls, task, object_id, scene_id, seed=0):
        d = rng_for("design", task, object_id, seed)
        s = rng_for("scene", task, scene_id, seed)
        shape = "box" if d.random() < 0.6 else "cylinder"
        half = (d.uniform(0.015, 0.03), d.uniform(0.012, 0.026), d.uniform(0.02, 0.05))
        mass = d.uniform(0.05, 0.5)
        fragile = d.uniform(5, 10) if (d.random() < 0.3 and mass < 0.25) else float("inf")
        return cls(task, int(object_id), int(scene_id), shape, half, float(mass),
                   (float(d.uniform(-0.4, 0.4) * half[0]), float(d.uniform(-0.3, 0.3) * half[2])),
                   float(s.uniform(0.3, 1.0)), float(fragile), float(s.uniform(-0.1, 0.1)),
                   tuple(s.normal(0, 0.0015, 2)), Look.sample(s))

    @property
    def start_z(self):
        return self.half[2]

    def policy_obs(self):
        hx, hy, hz = self.half
        return np.array([hx / 0.03, hy / 0.03, hz / 0.05, float(self.shape == "cylinder")], np.float32)

    def to_xml(self) -> str:
        hx, hy, hz = self.half
        geom = (f'<geom name="obj" class="obj" type="box" size="{_f(hx, hy, hz)}"'
                if self.shape == "box" else
                f'<geom name="obj" class="obj" type="cylinder" size="{_f(hy, hz)}"')
        inertia = f'<inertial pos="{_f(self.com[0], 0, self.com[1])}" mass="{self.mass:.4g}" diaginertia="{_f(*(self.mass * np.array([hy*hy+hz*hz, hx*hx+hz*hz, hx*hx+hy*hy]) / 3))}"/>'
        j = self.look.cam_jitter
        fo = hy + 0.012
        return (_header(self.look) + f"""
    <camera name="scene" pos="{_f(j[0], -0.30 + j[1], 0.14 + j[2])}" xyaxes="1 0 0 0 0.42 0.91" fovy="40"/>
    <geom name="table" class="static" type="plane" size="0.4 0.4 0.01"/>
    <body name="obj" pos="0 0 {hz + 0.0005:.6g}" euler="0 0 {self.yaw:.4g}">
      <freejoint name="obj"/>
      {inertia}
      {geom} friction="{self.friction:.3g} 0.01 0.001" mass="0"/>
    </body>
    {gripper_xml((0, 0, 2 * hz + 0.06), fo, fo + 0.002)}
  </worldbody>""" + ACTUATORS)


def sample_scene(task, object_id, scene_id, seed=0):
    return (GraspScene if task == "grasp" else InsertScene).sample(task, object_id, scene_id, seed)

