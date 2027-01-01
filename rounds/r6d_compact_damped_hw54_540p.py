"""Round 6d: Compact 577B / 540p Zero-GD Pure HL — Tikhonov-damped cov deskew (d+=12, /5.8) + 6-ch 3x3 HW54 + u32-Base5."""

from __future__ import annotations

import numpy as np

ROUND_NAME = "r6d_compact_damped_hw54_540p"
WEIGHT_BASE = 5
FEAT_DIM = 54
L2_NORM_FEATURES = True


def extract_batch(imgs: np.ndarray) -> np.ndarray:
    """3x3 trimmed sum + Tikhonov-damped affine-invariant deskew + all 6 half-wave channels on 3x3 step-5 grid (54d)."""
    n = len(imgs)
    out = np.empty((n, FEAT_DIM), dtype=np.float64)
    g = np.c_[-5:6:5]
    yv, uv = np.where(np.ones((28, 28)))

    for start in range(0, n, 4096):
        end = min(start + 4096, n)
        chunk = imgs[start:end]
        st = np.stack([np.roll(chunk, divmod(k, 3), axis=(1, 2)) for k in range(9)], axis=0)
        st.sort(axis=0)
        xs = st[2:7].sum(axis=0)
        dy, dx = np.gradient(xs, axis=(1, 2))
        ch = np.maximum(0.0, np.stack([dy, -dy, dx, -dx, dy + dx, dy - dx], axis=1)).reshape(
            end - start, 6, 784
        )
        for j in range(end - start):
            xi = xs[j]
            w_pts = np.where(xi > np.mean(xi) + np.std(xi))
            d_var, e_cov = np.cov(w_pts)[0]
            d_var = d_var + 12.0
            a_cy, b_cx = np.mean(w_pts, axis=1)
            s = (d_var ** 0.5) / 5.8
            v = yv - a_cy
            u = uv - b_cx
            a = 0.8 ** (g - v / s) ** 2
            b = 0.8 ** (g - (u - (e_cov / d_var) * v) / s) ** 2
            out[start + j] = np.ravel((a * ch[j][:, None]) @ b.T) ** 0.5
    return out


def render_standalone_ascii(w_ascii: bytes) -> str:
    """Render standalone printable-ASCII snippet (361B code + 216B u32-Base5 weights = 577B, 540p, 0 GD)."""
    assert len(w_ascii) == 4 * FEAT_DIM
    w_str = w_ascii.decode("ascii")
    return (
        "from numpy import*\n"
        "X=sort([roll(X,divmod(i,3),(0,1))for i in r_[:9]],0)[2:7].sum(0)\n"
        "W=where(X>mean(X)+std(X));v,u=where(X>-1)-mean(W,1)[:,None];d,e=cov(W)[0];d+=12;s=d**.5/5.8\n"
        "a,b=[.8**(c_[-5:6:5]-Z/s)**2 for Z in(v,u-e/d*v)];y,x=reshape(gradient(X),(2,-1))\n"
        f'p=argmin((frombuffer(b"{w_str}","I")//5**c_[:10]%5-2)'
        "@ravel(a*maximum(0,[y,-y,x,-x,y+x,y-x])[:,None]@b.T)**.5)"
    )
