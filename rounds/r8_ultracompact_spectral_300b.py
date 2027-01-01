"""Round 8: Ultra-Compact 300B / 250p spectral-spatial 2D low-freq Hessian with centroid alignment & 2x2 smooth (0 GD)."""

from __future__ import annotations

import numpy as np

ROUND_NAME = "r8_ultracompact_spectral_300b"
WEIGHT_BASE = 5
FEAT_DIM = 25
L2_NORM_FEATURES = True


def extract_batch(imgs: np.ndarray) -> np.ndarray:
    """Zero-mean origin-centroid alignment + 2x2 box smooth + 2D low-frequency irfftn(X*d(d(X))) (25d)."""
    n = len(imgs)
    out = np.empty((n, FEAT_DIM), dtype=np.float64)

    for start in range(0, n, 2048):
        end = min(start + 2048, n)
        bs = end - start
        xs = np.empty((bs, 28, 28), dtype=imgs.dtype)
        for j in range(bs):
            xj = imgs[start + j] - np.mean(imgs[start + j])
            for k in (0, 1):
                xj = np.roll(xj, -int(np.mean(np.where(xj > 0)[k])), k)
                xj = xj + np.roll(xj, 1, k)
            xs[j] = xj
        d1 = np.stack(np.gradient(xs, axis=(1, 2)), axis=1)
        d2 = np.stack(np.gradient(d1, axis=(1, 2, 3)), axis=1)
        spec = np.fft.irfftn(xs[:, None, None, :, :] * d2, axes=(1, 2, 3, 4))
        spec_t = np.transpose(spec, (0, 4, 3, 2, 1))
        out[start:end] = spec_t[:, :3, :3, 0, :].reshape(bs, 27)[:, :FEAT_DIM]
    return out


def render_standalone_ascii(w_ascii: bytes) -> str:
    """Render standalone printable-ASCII snippet (200B code + 100B u32-Base5 weights = 300B, 250p, 0 GD)."""
    assert len(w_ascii) == 4 * FEAT_DIM
    w_str = w_ascii.decode("ascii")
    return (
        "from numpy import*\n"
        "d,r=gradient,roll;X=X-mean(X)\n"
        "for k in 0,1:X=r(X,-int(mean(where(X>0)[k])),k);X=X+r(X,1,k)\n"
        f'p=argmin((frombuffer(b"{w_str}","I")//5**c_[:10]%5-2)'
        "@fft.irfftn(X*d(d(X))).T[:3,:3,0].flat[:25])"
    )
