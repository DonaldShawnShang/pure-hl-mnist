"""Auto-synthesized pure-NumPy MNIST policy (v4_rff_jitter_ridge). Zero NN, zero backprop."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def _bilinear(c: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    x0 = np.floor(gx).astype(np.int32)
    y0 = np.floor(gy).astype(np.int32)
    wx, wy = gx - x0, gy - y0
    x0c, x1c = np.clip(x0, 0, 27), np.clip(x0 + 1, 0, 27)
    y0c, y1c = np.clip(y0, 0, 27), np.clip(y0 + 1, 0, 27)
    valid = ((gx >= -0.5) & (gx <= 27.5) & (gy >= -0.5) & (gy <= 27.5)).astype(np.float32)
    idx = np.arange(len(c))[:, None, None]
    return (((1.0 - wy) * (1.0 - wx) * c[idx, y0c, x0c]
             + (1.0 - wy) * wx * c[idx, y0c, x1c]
             + wy * (1.0 - wx) * c[idx, y1c, x0c]
             + wy * wx * c[idx, y1c, x1c]) * valid)

def _chunk_features(c: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
    pad = np.pad(c, ((0, 0), (1, 1), (1, 1)), mode='constant')
    win = sliding_window_view(pad, (3, 3), axis=(1, 2)).reshape(-1, 28, 28, 9)
    rk = np.partition(win, (2, 6), axis=-1)
    c = np.clip(c, rk[..., 2], rk[..., 6])
    fg = np.where(c > 0.25, c, 0.0)
    raw_mass = fg.sum(axis=(1, 2), keepdims=True)
    ok = raw_mass > 1.0
    mass = np.where(ok, raw_mass, 1.0)
    yy, xx = np.mgrid[0:28, 0:28].astype(np.float32)
    cx = np.where(ok, (fg * xx).sum(axis=(1, 2), keepdims=True) / mass, 13.5)
    cy = np.where(ok, (fg * yy).sum(axis=(1, 2), keepdims=True) / mass, 13.5)
    dx, dy = xx[None] - cx, yy[None] - cy
    uyy = np.where(ok, (fg * dy * dy).sum(axis=(1, 2), keepdims=True) / mass, 32.49) + 1e-4
    uxy = np.where(ok, (fg * dx * dy).sum(axis=(1, 2), keepdims=True) / mass, 0.0)
    shear = np.clip(uxy / uyy, -0.65, 0.65)
    scale = np.clip(np.sqrt(uyy) / 5.7, 0.65, 1.45)
    u, v = (xx[None] - 13.5) * scale, (yy[None] - 13.5) * scale
    c = _bilinear(c, cx + u + shear * v, cy + v)
    c = c / (c.max(axis=(1, 2), keepdims=True) + 1e-5)
    p = np.pad(c, ((0, 0), (1, 1), (1, 1)), mode='constant')
    s = (p[:, :-2, :] + 2.0 * p[:, 1:-1, :] + p[:, 2:, :]) * 0.25
    s = (s[:, :, :-2] + 2.0 * s[:, :, 1:-1] + s[:, :, 2:]) * 0.25
    ps = np.pad(s, ((0, 0), (1, 1), (1, 1)), mode='constant')
    gx = ps[:, 1:-1, 2:] - ps[:, 1:-1, :-2]
    gy = ps[:, 2:, 1:-1] - ps[:, :-2, 1:-1]
    ths = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False, dtype=np.float32)
    dirs = np.maximum(0.0, gx[..., None] * np.cos(ths) + gy[..., None] * np.sin(ths))
    feats = []
    for g in (2, 4, 7):
        bs = 28 // g
        b = dirs.reshape(len(c), g, bs, g, bs, 8).mean(axis=(2, 4)).reshape(len(c), -1)
        feats.append(b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-4))
    low = s.reshape(len(c), 7, 4, 7, 4).mean(axis=(2, 4)).reshape(len(c), -1)
    feats.append(low / (np.linalg.norm(low, axis=1, keepdims=True) + 1e-4))
    h = np.concatenate(feats, axis=1)
    z = np.maximum(0.0, h @ params['proj'] + params['bias'])
    return np.concatenate([h, z / np.sqrt(2048.0)], axis=1)

def extract_features(imgs: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate([_chunk_features(imgs[i : i + 4096], params) for i in range(0, len(imgs), 4096)], axis=0)

def predict(imgs: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
    preds = [(_chunk_features(imgs[i : i + 4096], params) @ params['W'] + params['b']).argmax(axis=1) for i in range(0, len(imgs), 4096)]
    return np.concatenate(preds, axis=0)

if __name__ == "__main__":
    script_path = __file__.replace("\\", "/")
    base = script_path.rsplit("/", 1)[0]
    params = dict(np.load(base + "/evolved_weights.npz"))
    try:
        data = np.load(base + "/mnist.npz")
    except OSError:
        data = np.load("/".join(script_path.split("/")[:3]) + "/.keras/datasets/mnist.npz")
    x_te = data["x_test"].astype(np.float32) / 255.0
    y_te = data["y_test"].astype(np.int64)
    acc = float((predict(x_te, params) == y_te).mean())
    print(f"Standalone evolved_policy.py clean MNIST test acc (N={len(y_te)}): {acc * 100:.2f}%")
