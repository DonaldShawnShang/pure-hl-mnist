"""Round 1: 3x3 rank-order impulse clamp + full 4x4 interior polarity + Fisher root-power norm."""

from __future__ import annotations

import numpy as np

ROUND_NAME = "r1_rank_clamp_rootnorm"
WEIGHT_BASE = 7
FEAT_DIM = 80


def extract_batch(imgs: np.ndarray) -> np.ndarray:
    """Rank-clamp salt/pepper spikes, keep all 5x16 ST+polarity cells, apply signed sqrt + L2 norm."""
    out = np.empty((len(imgs), FEAT_DIM), dtype=np.float64)
    cg, rg = np.c_[:4] * 4, np.r_[7:35]
    for i, img in enumerate(imgs):
        x0 = img.astype(np.float64)
        s = np.sort([np.roll(x0, (k // 3 - 1, k % 3 - 1), (0, 1)) for k in range(9)], axis=0)
        m = np.clip(x0, s[2], s[6])
        for k in (0, 1):
            m = m + np.roll(m, 1, k) + np.roll(m, -1, k)
        y, x = [np.roll(m, -1, k) - np.roll(m, 1, k) for k in (0, 1)]
        wh = np.where(m > m.max() / 2.0)
        a = 0.76 ** (np.mean(wh[0]) + cg - rg) ** 2
        b = 0.76 ** (np.mean(wh[1]) + cg - rg) ** 2
        z = np.ravel(a @ [y * y - x * x, 2 * y * x, y * y + x * x, 5 * y, 5 * x] @ b.T)
        z = np.sign(z) * (np.abs(z) ** 0.5)
        out[i] = z / (np.linalg.norm(z) + 1e-9)
    return out


def render_standalone_ascii(w_ascii: bytes) -> str:
    """Render standalone printable-ASCII snippet (Base-7 400B weights, zero GD)."""
    assert len(w_ascii) == 400
    w_str = w_ascii.decode("ascii")
    return (
        "from numpy import*\n"
        "r=roll\n"
        "S=sort([r(X,(i//3-1,i%3-1),(0,1))for i in r_[:9]],0);M=clip(X,S[2],S[6])\n"
        "for k in 0,1:M=M+r(M,1,k)+r(M,-1,k)\n"
        "y,x=[r(M,-1,k)-r(M,1,k)for k in(0,1)]\n"
        "a,b=[.76**(mean(z)+c_[:4]*4-r_[7:35])**2 for z in where(M>M.max()/2)]\n"
        "Z=ravel(a@[y*y-x*x,2*y*x,y*y+x*x,5*y,5*x]@b.T)\n"
        f'p=argmin((reshape(divmod(r_[*b"{w_str}"]-35,7),(10,80))-3)@(sign(Z)*abs(Z)**.5))'
    )
