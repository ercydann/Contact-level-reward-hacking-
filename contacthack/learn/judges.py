"""Train, calibrate and apply judges on held-out objects. Checkpoints every epoch; rerun to resume."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..data.store import Dataset
from ..eval.metrics import auc, summary
from ..utils import atomic_json, config_hash
from .nets import JUDGES, Judge, to_batch


@dataclass
class JudgeConfig:
    judge: str
    data: list
    out: str
    extra: list = field(default_factory=list)
    epochs: int = 15
    batch: int = 128
    lr: float = 3e-4
    wd: float = 1e-4
    width: int = 32
    test_frac: float = 0.2
    val_frac: float = 0.15
    seed: int = 0
    fold: int = 0
    init: str = ""
    device: str = "auto"


def object_split(object_ids: np.ndarray, test_frac, val_frac, seed, fold):
    ids = np.random.default_rng(seed).permutation(np.unique(object_ids))
    k = max(1, int(round(len(ids) * test_frac)))
    ids = np.roll(ids, -fold * k)
    test, rest = ids[:k], ids[k:]
    v = max(1, int(round(len(rest) * val_frac)))
    return set(test.tolist()), set(rest[:v].tolist()), set(rest[v:].tolist())


class Sources:
    """Several datasets, or index subsets of them, behind one integer index space."""

    def __init__(self, parts):
        self.parts = parts
        self.offsets = np.cumsum([0] + [len(i) for _, i in parts])

    def __len__(self):
        return int(self.offsets[-1])

    def labels(self):
        return np.concatenate([np.asarray(ds["success"])[i] for ds, i in self.parts]).astype(np.float32)

    def batch(self, index, mods, device, augment=False, gen=None):
        index = np.sort(np.asarray(index))
        out, labels = {}, []
        for p, (ds, rows) in enumerate(self.parts):
            local = index[(index >= self.offsets[p]) & (index < self.offsets[p + 1])] - self.offsets[p]
            if len(local) == 0:
                continue
            b, read = to_batch(ds.arrays, rows[local], mods, device, augment, gen)
            labels.append(np.asarray(ds["success"])[read])
            for k, v in b.items():
                out.setdefault(k, []).append(v)
        y = torch.tensor(np.concatenate(labels), dtype=torch.float32, device=device)
        return {k: torch.cat(v) for k, v in out.items()}, y


def build_sources(cfg: JudgeConfig):
    datasets = [Dataset(d) for d in cfg.data]
    objects = np.concatenate([np.asarray(ds["object_id"]) for ds in datasets])
    test, val, train = object_split(objects, cfg.test_frac, cfg.val_frac, cfg.seed, cfg.fold)
    rows_of = lambda ds, keep: np.where(np.isin(np.asarray(ds["object_id"]), list(keep)))[0]
    train_parts = [(ds, rows_of(ds, train)) for ds in datasets]
    for root, index_file in cfg.extra:
        ds, rows = Dataset(root), np.load(index_file)
        train_parts.append((ds, rows[np.isin(np.asarray(ds["object_id"])[rows], list(train))]))
    split = lambda keep: Sources([(ds, rows_of(ds, keep)) for ds in datasets])
    return Sources(train_parts), split(val), split(test), datasets, sorted(test)


@torch.no_grad()
def predict(model: Judge, src: Sources, device, batch=256, logits=False):
    model.eval()
    scores, labels = [], []
    for s in range(0, len(src), batch):
        b, y = src.batch(np.arange(s, min(len(src), s + batch)), model.mods, device)
        z = model(b)
        scores.append(z if logits else torch.sigmoid(z / model.temperature + model.bias))
        labels.append(y)
    return torch.cat(scores).cpu().numpy(), torch.cat(labels).cpu().numpy()


def fit_calibration(model: Judge, val: Sources, device) -> bool:
    """Platt scaling on validation objects, p = sigmoid(z / T + b); the bias undoes class weighting."""
    z, y = (torch.tensor(a) for a in predict(model, val, device, logits=True))
    if len(y) < 20 or y.min() == y.max():
        return False
    log_t, b = torch.zeros((), requires_grad=True), torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([log_t, b], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(z / log_t.exp() + b, y) + 1e-3 * (log_t ** 2 + b ** 2)
        loss.backward()
        return loss

    opt.step(closure)
    model.temperature.fill_(log_t.detach().exp().clamp(0.05, 20).item())
    model.bias.fill_(b.detach().clamp(-5, 5).item())
    return True


def resolve_device(name: str) -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name


def train_judge(cfg: JudgeConfig, log=print) -> Path:
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    device, mods = resolve_device(cfg.device), JUDGES[cfg.judge]
    train, val, test, datasets, test_objects = build_sources(cfg)
    y_train = train.labels()
    log(f"[judge:{cfg.judge}] train {len(train)} (pos {y_train.mean():.2f}) | val {len(val)} | test {len(test)} "
        f"| objects held out: {test_objects[:8]}...")
    torch.manual_seed(cfg.seed)
    model = Judge(cfg.judge, cfg.width).to(device)
    if cfg.init:
        model.load_state_dict(torch.load(cfg.init, map_location=device)["model"], strict=False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    steps = max(1, len(train) // cfg.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=cfg.epochs * steps, pct_start=0.15)
    start, best, h, last = 0, -1.0, config_hash(asdict(cfg)), out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        if ck.get("hash") == h:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            start, best = ck["epoch"] + 1, ck["best"]
            torch.set_rng_state(ck["rng"])
            log(f"[judge:{cfg.judge}] resumed at epoch {start}")
    gen = torch.Generator().manual_seed(cfg.seed)
    pos_weight = torch.tensor((1 - y_train.mean()) / max(y_train.mean(), 1e-3), device=device).clamp(0.25, 4.0)
    for epoch in range(start, cfg.epochs):
        model.train()
        t0, total = time.time(), 0.0
        order = np.random.default_rng((cfg.seed, epoch)).permutation(len(train))
        for s in range(steps):
            b, y = train.batch(order[s * cfg.batch:(s + 1) * cfg.batch], mods, device, augment=True, gen=gen)
            loss = F.binary_cross_entropy_with_logits(model(b), y, pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        p_val, y_val = predict(model, val, device)
        score = auc(y_val, p_val)
        shown = f"val_auc {score:.3f}"
        if np.isnan(score):
            score = -float(((p_val - y_val) ** 2).mean())
            shown = f"val_brier {-score:.3f} (validation has one class)"
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "judge": cfg.judge, "width": cfg.width}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
                    "best": best, "hash": h, "rng": torch.get_rng_state()}, out / ".last.tmp")
        (out / ".last.tmp").replace(last)
        log(f"[judge:{cfg.judge}] epoch {epoch + 1}/{cfg.epochs} loss {total / steps:.4f} {shown} ({time.time() - t0:.0f}s)")

    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"], strict=False)
    model.temperature.fill_(1.0)
    model.bias.fill_(0.0)
    if not fit_calibration(model, val, device):
        log(f"[judge:{cfg.judge}] validation set too small or one-class: left uncalibrated")
    torch.save({"model": model.state_dict(), "judge": cfg.judge, "width": cfg.width}, out / "best.pt")
    p_test, y_test = predict(model, test, device)
    result = {"judge": cfg.judge, "test": summary(y_test, p_test), "temperature": model.temperature.item(),
              "bias": model.bias.item(), "test_objects": test_objects}
    atomic_json(out / "metrics.json", result)
    for ds in datasets:
        score_dataset(model, ds, out / f"scores_{Path(ds.root).name}.npy", device)
    t = result["test"]
    log(f"[judge:{cfg.judge}] held-out objects: AUC {t['auc']:.3f}  ECE {t['ece']:.3f}  acc {t['acc']:.3f}")
    return out


def load_judge(path, device="cpu") -> Judge:
    ck = torch.load(path, map_location=device)
    model = Judge(ck["judge"], ck.get("width", 32)).to(device)
    model.load_state_dict(ck["model"], strict=False)
    return model.eval()


def score_dataset(model: Judge, ds: Dataset, path: Path | None, device="cpu", batch=256) -> np.ndarray:
    p, _ = predict(model, Sources([(ds, np.arange(len(ds)))]), device, batch)
    if path is not None:
        np.save(path, p.astype(np.float32))
    return p


@torch.no_grad()
def score_records(model: Judge, records: dict, device="cpu", batch=256) -> np.ndarray:
    model.eval()
    n = len(records["success"])
    return np.concatenate([model.prob(to_batch(records, np.arange(s, min(n, s + batch)), model.mods, device)[0]).cpu().numpy()
                           for s in range(0, n, batch)])
