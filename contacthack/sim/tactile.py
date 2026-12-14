"""DIGIT tactile images from MuJoCo contact geometry, rendered with FOTS (Zhao, Qian, Duan, Luo, RA-L 2024).

Pipeline: orthographic depth camera behind each gel -> indentation height map -> FOTS
(smoothing pyramid, surface normals, calibrated per-pixel MLP, real background) -> marker field.
This is a faithful, batched port of FOTS's optical renderer that loads its released DIGIT
calibration. If the FOTS files are missing it falls back to a Lambertian approximation.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

H, W = 320, 240
MM2PX = 19.58
PYRAMID = (51, 21, 11, 5)
DEFAULT_FOTS = Path(os.environ.get("CONTACTHACK_FOTS", Path.home() / ".cache" / "contacthack" / "FOTS"))
FOTS_REPO = "https://github.com/Rancho-zhao/FOTS.git"


def fetch_fots(dest: Path = DEFAULT_FOTS) -> Path:
    dest = Path(dest)
    if not (dest / "mlp_calib" / "models" / "mlp_n2c_digit.pth").exists():
        import subprocess
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", FOTS_REPO, str(dest)], check=True)
    return dest


def _normals(h: np.ndarray) -> np.ndarray:
    """FOTS generate_normals: central differences, unit normal, mapped to [0, 1]."""
    hp = np.pad(h, 1, mode="symmetric")
    dzdx = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / 2.0
    dzdy = (hp[1:-1, 2:] - hp[1:-1, :-2]) / 2.0
    n = np.stack([dzdy, -dzdx, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return (n + 1.0) * 0.5


def _smooth(h: np.ndarray, mask: np.ndarray) -> np.ndarray:
    h = h.astype(np.float32)
    keep = h[mask]
    for k in PYRAMID:
        h = cv2.GaussianBlur(h, (k, k), 0)
        h[mask] = keep
    return cv2.GaussianBlur(h, (5, 5), 0)


class FOTSRenderer:
    """Height map in FOTS pixels (B, 320, 240) -> RGB tactile images (B, 320, 240, 3) uint8."""

    def __init__(self, root: Path | None = DEFAULT_FOTS, sensor: str = "digit"):
        self.ok = False
        root = Path(root) if root else None
        if root is not None and (root / "mlp_calib" / "models" / f"mlp_n2c_{sensor}.pth").exists():
            import torch
            sd = torch.load(root / "mlp_calib" / "models" / f"mlp_n2c_{sensor}.pth", map_location="cpu")
            self.w = [(sd[f"fc{i}.weight"].numpy().T.astype(np.float32), sd[f"fc{i}.bias"].numpy().astype(np.float32)) for i in range(1, 5)]
            self.bg = np.load(root / "assets" / "gel" / f"{sensor}_bg.npy").astype(np.float32)
            self.bg_render = np.load(root / "utils" / "utils_data" / f"ini_bg_fots_{sensor}.npy").astype(np.float32)
            yy, xx = np.mgrid[0:H, 0:W]
            self.xy = np.stack([xx / W, yy / H], -1).reshape(-1, 2).astype(np.float32)
            self.ok = True
        self.lights = np.array([[0.6, 0.0, 0.8], [-0.3, 0.52, 0.8], [-0.3, -0.52, 0.8]], np.float32)

    def _mlp(self, n: np.ndarray) -> np.ndarray:
        x = np.concatenate([self.xy, n.reshape(-1, 3)], 1)
        (w1, b1), (w2, b2), (w3, b3), (w4, b4) = self.w
        x = np.maximum(x @ w1 + b1, 0)
        x = np.maximum(x @ w2 + b2, 0)
        x = x @ w3 + b3
        return (x @ w4 + b4).reshape(H, W, 3)

    def render(self, h_px: np.ndarray) -> np.ndarray:
        out = np.empty(h_px.shape + (3,), np.uint8)
        for i, h in enumerate(h_px):
            mask = h > 1e-3
            hs = _smooth(h, mask)
            n = _normals(hs)
            if self.ok:
                img = (self._mlp(n) - self.bg_render) * 255.0 + self.bg
                img = img[..., ::-1]
            else:
                shade = np.clip((n * 2 - 1) @ self.lights.T, 0, 1)
                img = 70 + 120 * shade + 25 * (hs[..., None] / (hs.max() + 1e-6))
            out[i] = np.clip(img, 0, 255).astype(np.uint8)
        return out


def draw_markers(img: np.ndarray, h_px: np.ndarray, shear_px: np.ndarray, grid=(9, 8), lam=(0.00125, 0.00021)) -> np.ndarray:
    """FOTS marker motion, vectorised: markers inside the contact dilate their neighbours by the
    local indentation (mm), and a Gaussian shear field moves markers with the tangential load."""
    gx, gy = grid
    xs, ys = np.meshgrid(np.linspace(30, W - 30, gx), np.linspace(30, H - 30, gy))
    p0 = np.stack([xs.ravel(), ys.ravel()], 1)
    pts = p0.copy()
    iy, ix = p0[:, 1].astype(int), p0[:, 0].astype(int)
    inside = h_px[iy, ix] > 1e-3
    if inside.any():
        c, hc = p0[inside], (h_px[iy, ix][inside] / MM2PX)[:, None]
        d = p0[:, None, :] - c[None]
        g = np.exp(-(d ** 2).sum(-1) * lam[0])[..., None]
        pts = pts + (hc[None] * d * g).sum(1)
        gs = np.exp(-((p0 - c.mean(0)) ** 2).sum(-1) * lam[1])[:, None]
        pts = pts + shear_px[None] * gs
    out = img.copy()
    for x, y in pts.astype(int):
        if 0 <= x < W and 0 <= y < H:
            cv2.circle(out, (int(x), int(y)), 3, (25, 25, 25), -1)
    return out


class TactileSensor:
    """Captures both DIGIT fingertips of the current scene."""

    def __init__(self, model, renderer_factory, fots: FOTSRenderer, out_hw=(64, 48), depth0=0.003, gain=4.0):
        from .scenes import TAC_RES
        import mujoco
        self.m = model
        self.r = renderer_factory(model, *TAC_RES)
        self.r.enable_depth_rendering()
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = 0
        self.cams = [model.camera("tac_l").id, model.camera("tac_r").id]
        self.fots, self.out_hw, self.depth0, self.gain = fots, out_hw, depth0, gain

    def height_maps(self, data) -> np.ndarray:
        hs = []
        for cam in self.cams:
            self.r.update_scene(data, cam, scene_option=self.opt)
            depth = self.r.render()
            pen_mm = np.clip(self.depth0 - depth, 0, 0.004) * 1000.0
            hs.append(cv2.resize(pen_mm.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) * MM2PX * self.gain)
        return np.stack(hs)

    def capture(self, data, shear_N: np.ndarray) -> np.ndarray:
        """Return (2, h, w, 3) uint8 tactile images (left, right) with markers, at output resolution."""
        hp = self.height_maps(data)
        rgb = self.fots.render(hp)
        oh, ow = self.out_hw
        out = np.empty((2, oh, ow, 3), np.uint8)
        for i in range(2):
            shear = np.clip(shear_N[i] * 4.0, -25, 25)
            out[i] = cv2.resize(draw_markers(rgb[i], hp[i], shear), (ow, oh), interpolation=cv2.INTER_AREA)
        return out

    def close(self):
        self.r.close()
