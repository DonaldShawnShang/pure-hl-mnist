"""Round 2: Add foreground 2nd-moment slant & scale deskewing to 80d structure-tensor grid."""

from __future__ import annotations

import numpy as np

ROUND_NAME = "r2_moment_deskew_st80"
WEIGHT_BASE = 7
FEAT_DIM = 80


def extract_batch(imgs: np.ndarray) -> np.ndarray:
    """Rank-clamp + 2nd-moment shear/scale deskewed 4x4 RBF pooling over 5 ST+polarity channels."""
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
        ch = np.stack([y * y - x * x, 2.0 * y * x, y * y + x * x, 5.0 * y, 5.0 * x], axis=0)
        z = np.ravel(np.einsum("cij,yij,xij->cyx", ch, a, b))
        z = np.sign(z) * (np.abs(z) ** 0.5)
        out[i] = z / (np.linalg.norm(z) + 1e-9)
    return out


def render_standalone_ascii(w_ascii: bytes) -> str:
    """Render standalone printable-ASCII snippet (Base-7 400B weights, zero GD)."""
    assert len(w_ascii) == 400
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
        'Z=ravel(einsum("cij,yij,xij->cyx",[y*y-x*x,2*y*x,y*y+x*x,5*y,5*x],a,b))\n'
        f'p=argmin((reshape(divmod(r_[*b"{w_str}"]-35,7),(10,80))-3)@(sign(Z)*abs(Z)**.5))'
    )
