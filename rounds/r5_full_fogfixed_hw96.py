"""Round 5: Full-tier fog_contrast invariance fix via DC floor subtraction M -= M.min() (999B, 960p)."""

from __future__ import annotations

import numpy as np

ROUND_NAME = "r5_full_fogfixed_hw96"
WEIGHT_BASE = 7
FEAT_DIM = 96
L2_NORM_FEATURES = False


def extract_batch(imgs: np.ndarray) -> np.ndarray:
    """Rank-clamp + DC floor subtraction + 2nd-moment deskew + 6 half-wave edge channels."""
    n = len(imgs)
    out = np.empty((n, FEAT_DIM), dtype=np.float64)
    y_grid, x_grid = np.mgrid[:28, :28].astype(np.float64)
    y_flat = y_grid.ravel()
    x_flat = x_grid.ravel()
    c = np.c_[-6:7:4]
    for start in range(0, n, 4096):
        end = min(start + 4096, n)
        chunk = imgs[start:end].astype(np.float64)
        st = np.stack(
            [np.roll(chunk, (k // 3 - 1, k % 3 - 1), axis=(1, 2)) for k in range(9)], axis=0
        )
        st.sort(axis=0)
        m = np.clip(chunk, st[2], st[6])
        for ax in (1, 2):
            m = m + np.roll(m, 1, ax) + np.roll(m, -1, ax)
        m = m - m.min(axis=(1, 2), keepdims=True)
        dy = np.roll(m, -1, axis=1) - np.roll(m, 1, axis=1)
        dx = np.roll(m, -1, axis=2) - np.roll(m, 1, axis=2)
        ch = np.maximum(0.0, np.stack([dy, -dy, dx, -dx, dy + dx, dy - dx], axis=1)).reshape(
            end - start, 6, 784
        )
        for j in range(end - start):
            mj = m[j].ravel()
            q = mj * (mj > mj.max() / 3.0)
            mass = float(q.sum()) + 1e-9
            v = y_flat - float(np.dot(q, y_flat)) / mass
            u = x_flat - float(np.dot(q, x_flat)) / mass
            vy = float(np.dot(q, v * v)) / mass + 1.0
            sc = float(np.clip((vy ** 0.5) / 5.6, 0.7, 1.4))
            sh = float(np.clip(float(np.dot(q, u * v)) / mass / vy, -0.6, 0.6))
            a = 0.76 ** (c - v / sc) ** 2
            b = 0.76 ** (c - (u - sh * v) / sc) ** 2
            z = np.ravel(((a * ch[j][:, None]) @ b.T) ** 0.5)
            out[start + j] = z / (np.linalg.norm(z) + 1e-9)
    return out


def render_standalone_ascii(w_ascii: bytes) -> str:
    """Render standalone printable-ASCII snippet (519B code + 480B Base-7 weights = 999B, 0 GD)."""
    assert len(w_ascii) == 480
    w_str = w_ascii.decode("ascii")
    return (
        "from numpy import*\n"
        "r,Y,U=roll,*mgrid[:28,:28]\n"
        "S=sort([r(X,(i//3-1,i%3-1),(0,1))for i in r_[:9]],0);M=clip(X,S[2],S[6])\n"
        "for k in 0,1:M+=r(M,1,k)+r(M,-1,k)\n"
        "M-=M.min();Q=M*(M>M.max()/3);m=Q.sum()+1e-9\n"
        "v,u=[Z-sum(Q*Z)/m for Z in(Y,U)];w=sum(Q*v*v)/m+1;s=clip(w**.5/5.6,.7,1.4)\n"
        "a,b=[.76**(c_[-6:7:4][:,None]-Z/s)**2 for Z in(v,u-clip(sum(Q*u*v)/m/w,-.6,.6)*v)]\n"
        "y,x=[r(M,-1,k)-r(M,1,k)for k in(0,1)]\n"
        f'p=argmin((reshape(divmod(r_[*b"{w_str}"]-35,7),(10,96))-3)'
        '@ravel(einsum("cij,yij,xij->cyx",maximum(0,[y,-y,x,-x,y+x,y-x]),a,b)**.5))'
    )
