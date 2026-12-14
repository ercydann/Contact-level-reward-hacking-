"""Judges: small encoders per sensor, fused by an MLP head, with Platt calibration."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..sim.tasks import GEL_CHANNELS, TRACE_CH

JUDGES = {
    "camera": ("cam",),
    "wrist": ("wrist",),
    "touch": ("tac", "gel"),
    "touchrm": ("cam", "wrist", "tac", "trace"),
}
IMAGE_DIM, TRACE_DIM = 128, 64


def conv_block(cin, cout, k, stride):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, bias=False), nn.GroupNorm(8, cout), nn.SiLU())


class ImageEncoder(nn.Module):
    def __init__(self, cin=3, width=32, out=IMAGE_DIM):
        super().__init__()
        w = width
        self.net = nn.Sequential(conv_block(cin, w, 5, 2), conv_block(w, 2 * w, 3, 2), conv_block(2 * w, 2 * w, 3, 1),
                                 conv_block(2 * w, 4 * w, 3, 2), conv_block(4 * w, 4 * w, 3, 2))
        self.proj = nn.Linear(4 * w, out)

    def forward(self, x):
        return self.proj(self.net(x).mean((2, 3)))


class TraceEncoder(nn.Module):
    """Force traces in newtons, shape (B, T, C)."""

    def __init__(self, cin, out=TRACE_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(cin, 32, 5, 2, 2), nn.SiLU(), nn.Conv1d(32, 64, 5, 2, 2), nn.SiLU(),
                                 nn.Conv1d(64, 64, 3, 2, 1), nn.SiLU())
        self.proj = nn.Linear(128, out)

    def forward(self, x):
        h = self.net(torch.log1p(x.clamp_min(0)).transpose(1, 2))
        return self.proj(torch.cat([h.mean(2), h.amax(2)], 1))


def _encoder(modality: str, width: int) -> tuple[nn.Module, int]:
    return {
        "cam": lambda: (ImageEncoder(3, width), IMAGE_DIM),
        "wrist": lambda: (ImageEncoder(3, width), IMAGE_DIM),
        "tac": lambda: (ImageEncoder(18, width), IMAGE_DIM),
        "trace": lambda: (TraceEncoder(len(TRACE_CH)), TRACE_DIM),
        "gel": lambda: (TraceEncoder(GEL_CHANNELS), TRACE_DIM),
    }[modality]()


class Judge(nn.Module):
    """p(success | what this judge can sense), calibrated as sigmoid(z / temperature + bias)."""

    def __init__(self, name: str, width=32):
        super().__init__()
        self.name, self.mods = name, JUDGES[name]
        encoders = {m: _encoder(m, width) for m in self.mods}
        self.enc = nn.ModuleDict({m: e for m, (e, _) in encoders.items()})
        dim = sum(d for _, d in encoders.values())
        self.head = nn.Sequential(nn.Linear(dim, 128), nn.SiLU(), nn.Dropout(0.1), nn.Linear(128, 1))
        self.register_buffer("temperature", torch.ones(()))
        self.register_buffer("bias", torch.zeros(()))

    def forward(self, batch: dict) -> torch.Tensor:
        return self.head(torch.cat([self.enc[m](batch[m]) for m in self.mods], 1)).squeeze(1)

    def prob(self, batch):
        return torch.sigmoid(self(batch) / self.temperature + self.bias)


def to_batch(arrays: dict, index, mods, device="cpu", augment=False, gen: torch.Generator | None = None):
    """uint8 images and float16 traces to float tensors. Reads in sorted order, which is much faster on
    memory-mapped arrays, and returns that order with the batch."""
    index = np.sort(np.asarray(index))
    out = {}
    for m in mods:
        a = np.asarray(arrays["trace" if m == "gel" else m][index])
        if m in ("cam", "wrist"):
            t = torch.from_numpy(a).permute(0, 3, 1, 2).float().div_(255)
        elif m == "tac":
            b, frames, fingers, h, w, c = a.shape
            t = torch.from_numpy(a).permute(0, 1, 2, 5, 3, 4).reshape(b, frames * fingers * c, h, w).float().div_(255)
        else:
            t = torch.from_numpy((a[..., :GEL_CHANNELS] if m == "gel" else a).astype(np.float32))
        if augment and m in ("cam", "wrist", "tac"):
            t = random_shift(t, 2 if m == "tac" else 4, gen)
        out[m] = t.to(device)
    return out, index


def random_shift(x, pad, gen=None):
    b, _, h, w = x.shape
    padded = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    ox = torch.randint(0, 2 * pad + 1, (b,), generator=gen)
    oy = torch.randint(0, 2 * pad + 1, (b,), generator=gen)
    rows = (oy[:, None] + torch.arange(h)[None])[:, :, None].expand(b, h, w)
    cols = (ox[:, None] + torch.arange(w)[None])[:, None, :].expand(b, h, w)
    batch = torch.arange(b)[:, None, None].expand(b, h, w)
    return padded.permute(0, 2, 3, 1)[batch, rows, cols].permute(0, 3, 1, 2)
