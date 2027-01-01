"""Round 6a: Compact <=580B / <=560p Zero-GD Pure HL — 3x3 trimmed sum + 12-circle 4x4 deskewed grid + u32-Base5."""

from __future__ import annotations

import numpy as np

ROUND_NAME = "r6a_compact_trim_u32b5_510p"
WEIGHT_BASE = 5
FEAT_DIM = 51
L2_NORM_FEATURES = True


def extract_batch(imgs: np.ndarray) -> np.ndarray:
    """3x3 trimmed sum + affine-invariant foreground deskew + 5 half-wave channels on 12-circle grid (51d)."""
    n = len(imgs)
    out = np.empty((n, FEAT_DIM), dtype=np.float64)
    g = np.c_[-2, 2, -6, 6].T
    y_grid, u_grid, *_ = np.ogrid[:28, :28, :1, :1]
    mask = (g * g.T % 9) > 0

    for start in range(0, n, 4096):
        end = min(start + 4096, n)
        chunk = imgs[start:end]
        st = np.stack([np.roll(chunk, divmod(k, 3), axis=(1, 2)) for k in range(9)], axis=0)
        st.sort(axis=0)
        xs = st[2:7].sum(axis=0)
        dy, dx = np.gradient(xs, axis=(1, 2))
        ch = np.maximum(0.0, np.stack([dy, -dy, dx, -dx, dy + dx], axis=1))
        for j in range(end - start):
            xi = xs[j]
            w_pts = np.where(xi > np.mean(xi) + np.std(xi))
            d_var, e_cov = np.cov(w_pts)[0]
            a_cy, b_cx = np.mean(w_pts, axis=1)
            s = (d_var ** 0.5) / 5.0
            v = (y_grid - a_cy) / s
            kern = (0.76 ** ((v - g) ** 2 + ((u_grid - b_cx) / s - (e_cov / d_var) * v - g.T) ** 2))[..., mask]
            out[start + j] = (ch[j].reshape(5, 784) @ kern.reshape(784, 12)).ravel()[:FEAT_DIM] ** 0.5
    return out


def render_standalone_ascii(w_ascii: bytes) -> str:
    """Render standalone printable-ASCII snippet (373B code + 204B u32-Base5 weights = 577B, 510p, 0 GD)."""
    assert len(w_ascii) == 4 * FEAT_DIM
    w_str = w_ascii.decode("ascii")
    return (
        "from numpy import*\n"
        "g=c_[-2,2,-6,6].T;Y,U,*_=ogrid[:28,:28,:1,:1]\n"
        "X=sort([roll(X,divmod(i,3),(0,1))for i in r_[:9]],0)[2:7].sum(0)\n"
        "W=where(X>mean(X)+std(X));d,e=cov(W)[0];a,b=mean(W,1);s=d**.5/5;v=(Y-a)/s;y,x=gradient(X)\n"
        f'p=argmin((frombuffer(b"{w_str}","I")//5**c_[:10]%5-2)'
        "@tensordot(maximum(0,[y,-y,x,-x,y+x]),.76**((v-g)**2+((U-b)/s-e/d*v-g.T)**2))[...,g*g.T%9>0].flat[:51]**.5)"
    )
