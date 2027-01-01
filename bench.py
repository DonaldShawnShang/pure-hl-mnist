"""Minimal MNIST pixel-jitter benchmark, failure attribution, and regression gate."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

_LOCAL_MNIST = Path(__file__).resolve().parent / "mnist.npz"
MNIST_PATH = os.environ.get(
    "MNIST_PATH",
    str(_LOCAL_MNIST if _LOCAL_MNIST.exists() else Path.home() / ".keras/datasets/mnist.npz"),
)
REGIMES = ("clean", "shift", "deform", "impulse", "combo")


def load_mnist(
    path: str = MNIST_PATH,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Load local mnist.npz into search-train, search-val, full-train, and test splits."""
    data = np.load(path)
    x_tr = data["x_train"].astype(np.float32) / 255.0
    y_tr = data["y_train"].astype(np.int64)
    x_te = data["x_test"].astype(np.float32) / 255.0
    y_te = data["y_test"].astype(np.int64)
    return (
        (x_tr[:15000], y_tr[:15000]),
        (x_tr[50000:52000], y_tr[50000:52000]),
        (x_tr[:50000], y_tr[:50000]),
        (x_te, y_te),
    )


def bilinear_sample(imgs: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Vectorized bilinear sampler over (N, 28, 28) with zero padding outside bounds."""
    out = np.empty_like(imgs, dtype=np.float32)
    for i in range(0, len(imgs), 4096):
        c, x, y = imgs[i : i + 4096], gx[i : i + 4096], gy[i : i + 4096]
        x0 = np.floor(x).astype(np.int32)
        y0 = np.floor(y).astype(np.int32)
        wx, wy = x - x0, y - y0
        x0c, x1c = np.clip(x0, 0, 27), np.clip(x0 + 1, 0, 27)
        y0c, y1c = np.clip(y0, 0, 27), np.clip(y0 + 1, 0, 27)
        valid = ((x >= -0.5) & (x <= 27.5) & (y >= -0.5) & (y <= 27.5)).astype(np.float32)
        idx = np.arange(len(c))[:, None, None]
        sampled = (
            (1.0 - wy) * (1.0 - wx) * c[idx, y0c, x0c]
            + (1.0 - wy) * wx * c[idx, y0c, x1c]
            + wy * (1.0 - wx) * c[idx, y1c, x0c]
            + wy * wx * c[idx, y1c, x1c]
        )
        out[i : i + 4096] = sampled * valid
    return out


def build_jitter_suite(imgs: np.ndarray, seed: int = 42) -> dict[str, np.ndarray]:
    """Generate 5 deterministic evaluation regimes exposing pixel-jitter fragility."""
    rng = np.random.default_rng(seed)
    n = len(imgs)
    yy, xx = np.mgrid[0:28, 0:28].astype(np.float32)

    dx = rng.uniform(-3.0, 3.0, (n, 1, 1)).astype(np.float32)
    dy = rng.uniform(-3.0, 3.0, (n, 1, 1)).astype(np.float32)
    shift = bilinear_sample(imgs, xx[None] - dx, yy[None] - dy)

    ang = rng.uniform(-0.22, 0.22, (n, 1, 1)).astype(np.float32)
    sc = rng.uniform(0.86, 1.14, (n, 1, 1)).astype(np.float32)
    u, v = xx[None] - 13.5, yy[None] - 13.5
    jx = rng.normal(0.0, 0.45, (n, 28, 28)).astype(np.float32)
    jy = rng.normal(0.0, 0.45, (n, 28, 28)).astype(np.float32)
    deform = bilinear_sample(
        imgs,
        13.5 + sc * (np.cos(ang) * u - np.sin(ang) * v) + jx,
        13.5 + sc * (np.sin(ang) * u + np.cos(ang) * v) + jy,
    )

    sp = rng.random(imgs.shape)
    impulse = np.clip(imgs + rng.normal(0.0, 0.18, imgs.shape).astype(np.float32), 0.0, 1.0)
    impulse = np.where(sp < 0.04, 1.0, np.where(sp < 0.08, 0.0, impulse)).astype(np.float32)

    sp2 = rng.random(imgs.shape)
    combo = bilinear_sample(
        imgs,
        xx[None] - dx * (2.0 / 3.0) + jx * 0.8,
        yy[None] - dy * (2.0 / 3.0) + jy * 0.8,
    )
    combo = np.clip(combo + rng.normal(0.0, 0.14, imgs.shape).astype(np.float32), 0.0, 1.0)
    combo = np.where(sp2 < 0.03, 1.0, np.where(sp2 < 0.06, 0.0, combo)).astype(np.float32)

    return {"clean": imgs, "shift": shift, "deform": deform, "impulse": impulse, "combo": combo}


def apply_train_jitter(imgs: np.ndarray, seed: int = 7) -> np.ndarray:
    """Apply a single deterministic jitter pass for streaming closed-form Gram augmentation."""
    rng = np.random.default_rng(seed)
    n = len(imgs)
    yy, xx = np.mgrid[0:28, 0:28].astype(np.float32)
    dx = rng.uniform(-2.0, 2.0, (n, 1, 1)).astype(np.float32)
    dy = rng.uniform(-2.0, 2.0, (n, 1, 1)).astype(np.float32)
    ang = rng.uniform(-0.14, 0.14, (n, 1, 1)).astype(np.float32)
    sc = rng.uniform(0.90, 1.10, (n, 1, 1)).astype(np.float32)
    u, v = xx[None] - 13.5, yy[None] - 13.5
    warped = bilinear_sample(
        imgs,
        13.5 + sc * (np.cos(ang) * u - np.sin(ang) * v) - dx,
        13.5 + sc * (np.sin(ang) * u + np.cos(ang) * v) - dy,
    )
    sp = rng.random(imgs.shape)
    noisy = np.clip(warped + rng.normal(0.0, 0.10, imgs.shape).astype(np.float32), 0.0, 1.0)
    return np.where(sp < 0.02, 1.0, np.where(sp < 0.04, 0.0, noisy)).astype(np.float32)


def diagnose_and_gate(
    curr: dict[str, float],
    prev: dict[str, float] | None,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[bool, str, list[tuple[int, int, int]]]:
    """Enforce non-regression gate and attribute dominant failure mode from eval traces."""
    if prev is None:
        passed = True
    else:
        curr_mean = sum(curr.values()) / len(curr)
        prev_mean = sum(prev.values()) / len(prev)
        passed = curr_mean > prev_mean + 1e-4 and all(curr[k] >= prev[k] - 0.01 for k in curr)

    cm = np.bincount(y_true * 10 + y_pred, minlength=100).reshape(10, 10)
    np.fill_diagonal(cm, 0)
    flat_idx = np.argsort(cm.ravel())[::-1][:3]
    top_confusions = [(int(idx // 10), int(idx % 10), int(cm.ravel()[idx])) for idx in flat_idx]

    shift_gap = curr["clean"] - curr["shift"]
    imp_gap = curr["clean"] - curr["impulse"]
    if max(shift_gap, imp_gap) > 0.08:
        tag = "SHIFT_SENSITIVE" if shift_gap >= imp_gap else "IMPULSE_SENSITIVE"
    elif curr["deform"] < 0.93 or curr["clean"] < 0.92:
        tag = "DEFORM_SENSITIVE"
    elif curr["clean"] < 0.97 or curr["combo"] < 0.95:
        tag = "CAPACITY_BOTTLENECK"
    else:
        tag = "CONVERGED"
    return passed, tag, top_confusions
