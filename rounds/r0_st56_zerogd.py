"""Round 0: Exact ST56 explicit visual features trained strictly with Zero-GD (no Adam, no STE)."""

from __future__ import annotations

import numpy as np

ROUND_NAME = "r0_st56_zerogd"
WEIGHT_BASE = 7
FEAT_DIM = 56


def extract_batch(imgs: np.ndarray) -> np.ndarray:
    """3x3 box smooth + relative-peak centroid + 4x4 RBF + 2D structure tensor & corner polarity."""
    out = np.empty((len(imgs), FEAT_DIM), dtype=np.float64)
    cg, rg = np.c_[:4] * 4, np.r_[7:35]
    for i, img in enumerate(imgs):
        m = img.astype(np.float64)
        for k in (0, 1):
            m = m + np.roll(m, 1, k) + np.roll(m, -1, k)
        y, x = [np.roll(m, -1, k) - np.roll(m, 1, k) for k in (0, 1)]
        wh = np.where(m > m.max() / 2.0)
        a = 0.76 ** (np.mean(wh[0]) + cg - rg) ** 2
        b = 0.76 ** (np.mean(wh[1]) + cg - rg) ** 2
        z = a @ [y * y - x * x, 2 * y * x, y * y + x * x, 6 * y, 6 * x] @ b.T
        out[i] = np.r_[z[:3].flat, z[3:, ::3, ::3].flat]
    return out


def render_standalone_ascii(w_ascii: bytes) -> str:
    """Render exact 580B (300B code + 280B Base-7 weights) standalone printable-ASCII snippet."""
    assert len(w_ascii) == 280
    w_str = w_ascii.decode("ascii")
    return (
        "from numpy import*\n"
        "r,M=roll,X\n"
        "for k in 0,1:M=M+r(M,1,k)+r(M,-1,k)\n"
        "y,x=[r(M,-1,k)-r(M,1,k)for k in(0,1)]\n"
        "a,b=[.76**(mean(z)+c_[:4]*4-r_[7:35])**2 for z in where(M>M.max()/2)]\n"
        "Z=a@[y*y-x*x,2*y*x,y*y+x*x,6*y,6*x]@b.T\n"
        f'p=argmin((reshape(divmod(r_[*b"{w_str}"]-35,7),(10,56))-3)'
        "@r_[Z[:3].flat,Z[3:,::3,::3].flat])"
    )
