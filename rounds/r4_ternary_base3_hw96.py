"""Round 4: Storage-compression ablation — Base-3 ternary weights (240B) on r3 HW96 features."""

from __future__ import annotations

import numpy as np

ROUND_NAME = "r4_ternary_base3_hw96"
WEIGHT_BASE = 3
FEAT_DIM = 96


def extract_batch(imgs: np.ndarray) -> np.ndarray:
    """Identical r3 deskewed 6-channel half-wave features to isolate Base-3 vs Base-7 storage."""
    out = np.empty((len(imgs), FEAT_DIM), dtype=np.float64)
    y_grid, x_grid = np.mgrid[:28, :28].astype(np.float64)
    c = np.c_[-6:7:4][:, None]
    for i, img in enumerate(imgs):
        x0 = img.astype(np.float64)
        s = np.sort([np.roll(x0, (k // 3 - 1, k % 3 - 1), (0, 1)) for k in range(9)], axis=0)
        m = np.clip(x0, s[2], s[6])
        for k in (0, 1):
            m = m + np.roll(m, 1, k) + np.roll(m, -1, k)
        q = m * (m > m.max() / 3.0)
        mass = float(q.sum()) + 1e-9
        v = y_grid - float((q * y_grid).sum()) / mass
        u = x_grid - float((q * x_grid).sum()) / mass
        vy = float((q * v * v).sum()) / mass + 1.0
        sc = float(np.clip((vy ** 0.5) / 5.6, 0.7, 1.4))
        sh = float(np.clip(float((q * u * v).sum()) / mass / vy, -0.6, 0.6))
        u_d = (u - sh * v) / sc
        v_d = v / sc
        a = 0.76 ** (c - v_d) ** 2
        b = 0.76 ** (c - u_d) ** 2
        y = np.roll(m, -1, 0) - np.roll(m, 1, 0)
        x = np.roll(m, -1, 1) - np.roll(m, 1, 1)
        ch = np.maximum(0.0, [y, -y, x, -x, y + x, y - x])
        z = np.ravel(np.einsum("cij,yij,xij->cyx", ch, a, b) ** 0.5)
        out[i] = z / (np.linalg.norm(z) + 1e-9)
    return out


def render_standalone_ascii(w_ascii: bytes) -> str:
    """Render standalone printable-ASCII snippet with 240B Base-3 ternary weights (4 trits/byte)."""
    assert len(w_ascii) == 240
    w_str = w_ascii.decode("ascii")
    return (
        "from numpy import*\n"
        "r,Y,U=roll,*mgrid[:28,:28]\n"
        "S=sort([r(X,(i//3-1,i%3-1),(0,1))for i in r_[:9]],0);M=clip(X,S[2],S[6])\n"
        "for k in 0,1:M=M+r(M,1,k)+r(M,-1,k)\n"
        "Q=M*(M>M.max()/3);m=Q.sum()+1e-9\n"
        "v,u=[Z-sum(Q*Z)/m for Z in(Y,U)];w=sum(Q*v*v)/m+1;s=clip(w**.5/5.6,.7,1.4)\n"
        "a,b=[.76**(c_[-6:7:4][:,None]-Z/s)**2 for Z in(v,u-clip(sum(Q*u*v)/m/w,-.6,.6)*v)]\n"
        "y,x=[r(M,-1,k)-r(M,1,k)for k in(0,1)]\n"
        f't=r_[*b"{w_str}"]-35;t-=t>57\n'
        'p=argmin(((t[None]//c_[[27,9,3,1]]%3).reshape(10,96)-1)'
        '@ravel(einsum("cij,yij,xij->cyx",maximum(0,[y,-y,x,-x,y+x,y-x]),a,b)**.5))'
    )
