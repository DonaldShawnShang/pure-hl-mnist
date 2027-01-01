"""Round 7: Ultra-Compact <=300B / <=300p pure-spatial baseline (280B, 180p, 0 GD)."""

from __future__ import annotations

import numpy as np

ROUND_NAME = "r7_ultracompact_spatial_300b"
WEIGHT_BASE = 5
FEAT_DIM = 18
L2_NORM_FEATURES = True


def extract_batch(imgs: np.ndarray) -> np.ndarray:
    """Affine-invariant centroid alignment + 3x3 4-cardinal half-wave pooling (18d)."""
    n = len(imgs)
    out = np.empty((n, FEAT_DIM), dtype=np.float64)
    grid = np.c_[-5:6:5]
    idx28 = np.r_[:28]

    for start in range(0, n, 4096):
        end = min(start + 4096, n)
        chunk = imgs[start:end]
        dy, dx = np.gradient(chunk, axis=(1, 2))
        ch = np.maximum(0.0, np.stack([dy, -dy, dx, -dx], axis=1))
        for j in range(end - start):
            xi = chunk[j]
            w_pts = np.where(xi > np.mean(xi) + np.std(xi))
            a = 0.8 ** (grid + np.mean(w_pts[0]) - idx28) ** 2
            b = 0.8 ** (grid + np.mean(w_pts[1]) - idx28) ** 2
            out[start + j] = (a @ ch[j] @ b.T).T.flat[:FEAT_DIM] ** 0.5
    return out


def render_standalone_ascii(w_ascii: bytes) -> str:
    """Render standalone printable-ASCII snippet (208B code + 72B u32-Base5 weights = 280B, 180p, 0 GD)."""
    assert len(w_ascii) == 4 * FEAT_DIM
    w_str = w_ascii.decode("ascii")
    return (
        "from numpy import*\n"
        "W=where(X>mean(X)+std(X));a,b=[.8**(c_[-5:6:5]+mean(t)-r_[:28])**2 for t in W]\n"
        "y,x=gradient(X)\n"
        f'p=argmin((frombuffer(b"{w_str}","I")//5**c_[:10]%5-2)'
        "@(a@maximum(0,[y,-y,x,-x])@b.T).T.flat[:18]**.5)"
    )
