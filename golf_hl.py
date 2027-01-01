"""Dissect Cranmer 154B & elcronos 127B; evolve a 150B (<154B, 25B weights) zero-FFT pure-HL policy."""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np

from bench import (
    REGIMES,
    apply_train_jitter,
    build_jitter_suite,
    diagnose_and_gate,
    load_mnist,
)
from hl_mnist import assert_pure_numpy_ast, fmt_row

OUT_DIR = Path(__file__).resolve().parent

ELCRONOS_127B = (
    "from numpy import*;d=gradient;p=argmax("
    '[*b" me<o}EZ,>.$}%SG]xP(oOai\'kh;A&Js>VdC"]'
    "**c_[15:25]@fft.fftn(X*d(d(X))).T[:2,:3].flat)"
)
assert len(ELCRONOS_127B.encode("ascii")) == 127

CRANMER_154B = (
    "from numpy import*\n"
    "d=gradient\n"
    'p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]'
    "**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])"
)
assert len(CRANMER_154B.encode("ascii")) == 154

VALID_ASCII = np.array([b for b in range(32, 127) if b not in (34, 92)], dtype=np.int64)
CB_POW = (
    (VALID_ASCII[:, None] ** np.arange(11, 21, dtype=np.int64)).astype(np.float64) / (2.0**63)
).astype(np.float32)
ADJ_PAIRS_5X5 = [
    (5 * r1 + c1, 5 * r2 + c2)
    for r1 in range(5)
    for c1 in range(5)
    for r2 in range(5)
    for c2 in range(5)
    if (5 * r1 + c1) < (5 * r2 + c2) and abs(r1 - r2) <= 1 and abs(c1 - c2) <= 1
]


def elcronos_predict_batch(imgs: np.ndarray) -> np.ndarray:
    """Evaluate elcronos 127-byte FFT classifier on a batch of (28, 28) images."""
    w_int = np.array(
        [*b" me<o}EZ,>.$}%SG]xP(oOai'kh;A&Js>VdC"],
        dtype=np.int64,
    ) ** np.c_[15:25]
    preds = np.empty(len(imgs), dtype=np.int64)
    for i, img in enumerate(imgs):
        feat = np.fft.fftn(img * np.gradient(np.gradient(img))).T[:2, :3].ravel()
        preds[i] = int(np.argmax(w_int @ feat))
    return preds


def cranmer_predict_batch(imgs: np.ndarray) -> np.ndarray:
    """Evaluate Miles Cranmer's exact 154-byte classifier on a batch of (28, 28) images."""
    w_int = np.array(
        [*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"],
        dtype=np.int64,
    ) ** np.c_[11:21]
    preds = np.empty(len(imgs), dtype=np.int64)
    for i, img in enumerate(imgs):
        feat = np.fft.irfftn(img * np.gradient(np.gradient(img))).T[:, :3].flat[:57]
        preds[i] = int(np.argmin(w_int @ feat))
    return preds


def pure_hl_feat_batch(
    imgs: np.ndarray,
    stage: str = "hl3_rbf_pedestal",
    base: float = 0.7,
    bias: float = 2.0,
) -> np.ndarray:
    """Zero-FFT, zero-gradient pure spatial heuristic features matching standalone exec() bit-exact."""
    out = np.empty((len(imgs), 25), dtype=np.float64)
    cg5, rg_bin = np.c_[:5], np.r_[9:37]
    cg3, rg_rbf = np.c_[:5] * 3, np.r_[7:35]
    with np.errstate(invalid="ignore"):
        for i, img in enumerate(imgs):
            if stage == "hl0_fixed_grid":
                out[i] = np.ravel(img[4:24:4, 4:24:4])
                continue
            wh = np.where(img > 0.5)
            my, mx = np.mean(wh[0]), np.mean(wh[1])
            if stage == "hl1_centroid_bins":
                a = (rg_bin - my) // 4 == cg5
                b = (rg_bin - mx) // 4 == cg5
                out[i] = np.ravel(a @ img @ b.T)
            elif stage == "hl2_subpixel_rbf":
                a = base ** (my + cg3 - rg_rbf) ** 2
                b = base ** (mx + cg3 - rg_rbf) ** 2
                out[i] = np.ravel(a @ img @ b.T)
            elif stage == "hl3_rbf_pedestal":
                a = base ** (my + cg3 - rg_rbf) ** 2
                b = base ** (mx + cg3 - rg_rbf) ** 2
                out[i] = np.ravel(a @ img @ b.T - bias)
            else:
                raise ValueError(f"Unknown Pure-HL stage: {stage}")
    return out


def fit_pure_hl_ascii_weights(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    stage: str = "hl3_rbf_pedestal",
    base: float = 0.7,
    bias: float = 2.0,
    seeds: tuple[int, ...] = (0, 7, 42, 99),
    polish_n: int = 12000,
    n_sweeps: int = 2,
    jit_seed: int = 7,
) -> tuple[bytes, np.ndarray]:
    """Fit 25-byte printable-ASCII weights strictly on x_train via Simplex-STE + 2-Opt dithering."""
    f_clean = np.nan_to_num(pure_hl_feat_batch(x_tr, stage, base, bias), nan=0.0)
    f_jit = np.nan_to_num(
        pure_hl_feat_batch(apply_train_jitter(x_tr, seed=jit_seed), stage, base, bias), nan=0.0
    )
    fa = np.concatenate([f_clean, f_jit], axis=0)
    ya = np.concatenate([y_tr, y_tr], axis=0)
    fa_g = (fa / (np.sqrt(float((fa * fa).mean())) + 1e-12)).astype(np.float32)
    y_oh = np.eye(10, dtype=np.float32)[ya]

    k_dim, m_cb = 25, len(CB_POW)
    best_idx = np.zeros(k_dim, dtype=np.int64)
    best_acc = -1.0
    n_steps = 550
    bs = min(1500, len(fa_g))

    for sd in seeds:
        rng = np.random.default_rng(sd)
        z_logits = rng.normal(0.0, 0.5, (k_dim, m_cb)).astype(np.float32)
        mz = np.zeros_like(z_logits)
        vz = np.zeros_like(z_logits)
        log_tau = np.float32(1.2)
        mt, vt = np.float32(0.0), np.float32(0.0)

        for step in range(1, n_steps + 1):
            bi = rng.integers(0, len(fa_g), bs)
            fb, yb = fa_g[bi], y_oh[bi]
            temp = np.float32(max(0.20, 1.2 * (0.20 ** (step / float(n_steps)))))
            zs = (z_logits - z_logits.max(axis=1, keepdims=True)) / temp
            prob = np.exp(zs)
            prob /= prob.sum(axis=1, keepdims=True)
            if step > 150:
                p_hard = np.eye(m_cb, dtype=np.float32)[prob.argmax(axis=1)]
                p_eff = prob + (p_hard - prob)
            else:
                p_eff = prob
            w_eff = p_eff @ CB_POW
            tau_s = np.exp(log_tau)
            raw_s = -(fb @ w_eff)
            lg = tau_s * raw_s
            lg -= lg.max(axis=1, keepdims=True)
            pr = np.exp(lg)
            pr /= pr.sum(axis=1, keepdims=True)
            diff_p = (pr - yb) / np.float32(bs)
            g_tau = np.float32(float((diff_p * raw_s).sum()) * float(tau_s))
            g_w = -tau_s * (fb.T @ diff_p)
            g_p = g_w @ CB_POW.T
            g_z = prob * (g_p - (prob * g_p).sum(axis=1, keepdims=True)) / temp

            mz = np.float32(0.9) * mz + np.float32(0.1) * g_z
            vz = np.float32(0.999) * vz + np.float32(0.001) * (g_z * g_z)
            mt = np.float32(0.9) * mt + np.float32(0.1) * g_tau
            vt = np.float32(0.999) * vt + np.float32(0.001) * (g_tau * g_tau)
            lr = np.float32(0.18 * 0.5 * (1.0 + np.cos(np.pi * step / float(n_steps))))
            z_logits -= (
                lr
                * (mz / np.float32(1.0 - 0.9**step))
                / (np.sqrt(vz / np.float32(1.0 - 0.999**step)) + np.float32(1e-8))
            )
            log_tau = np.float32(
                np.clip(
                    float(log_tau)
                    - 0.05
                    * float(mt / (1.0 - 0.9**step))
                    / (np.sqrt(float(vt / (1.0 - 0.999**step))) + 1e-8),
                    -1.0,
                    3.5,
                )
            )

        idx = z_logits.argmax(axis=1)
        acc = float(((fa_g @ CB_POW[idx]).argmin(axis=1) == ya).mean())
        if acc > best_acc:
            best_acc, best_idx = acc, idx.copy()

    # Phase 2: Exact 1-Opt + Spatially-Adjacent 2-Opt coordinate polishing on clean + jitter slice
    n_half = min(polish_n // 2, len(f_clean))
    fs_idx = np.concatenate([np.arange(n_half), len(f_clean) + np.arange(n_half)])
    fs, ys = fa_g[fs_idx], ya[fs_idx]
    idx = best_idx.copy()
    scores = fs @ CB_POW[idx]
    rng = np.random.default_rng(123)

    for _ in range(n_sweeps):
        for j in rng.permutation(k_dim):
            base_s = scores - np.outer(fs[:, j], CB_POW[idx[j]])
            cand_s = base_s[None, :, :] + fs[None, :, j : j + 1] * CB_POW[:, None, :]
            bc = int((cand_s.argmin(axis=2) == ys[None, :]).sum(axis=1).argmax())
            if bc != idx[j]:
                idx[j] = bc
                scores = cand_s[bc]

        for j1, j2 in rng.permutation(ADJ_PAIRS_5X5):
            base_s = (
                scores
                - np.outer(fs[:, j1], CB_POW[idx[j1]])
                - np.outer(fs[:, j2], CB_POW[idx[j2]])
            )
            s1 = base_s + np.outer(fs[:, j2], CB_POW[idx[j2]])
            top1 = np.argsort(
                -((s1[None, :, :] + fs[None, :, j1 : j1 + 1] * CB_POW[:, None, :]).argmin(axis=2) == ys[None, :]).sum(axis=1)
            )[:14]
            s2 = base_s + np.outer(fs[:, j1], CB_POW[idx[j1]])
            top2 = np.argsort(
                -((s2[None, :, :] + fs[None, :, j2 : j2 + 1] * CB_POW[:, None, :]).argmin(axis=2) == ys[None, :]).sum(axis=1)
            )[:14]
            if idx[j1] not in top1:
                top1[0] = idx[j1]
            if idx[j2] not in top2:
                top2[0] = idx[j2]
            best_hits = int((scores.argmin(axis=1) == ys).sum())
            best_pair = (int(idx[j1]), int(idx[j2]))
            for c1 in top1:
                b1 = base_s + np.outer(fs[:, j1], CB_POW[c1])
                cs = b1[None, :, :] + fs[None, :, j2 : j2 + 1] * CB_POW[top2, None, :]
                hits = (cs.argmin(axis=2) == ys[None, :]).sum(axis=1)
                loc = int(hits.argmax())
                if int(hits[loc]) > best_hits:
                    best_hits = int(hits[loc])
                    best_pair = (int(c1), int(top2[loc]))
            if best_pair != (int(idx[j1]), int(idx[j2])):
                idx[j1], idx[j2] = best_pair
                scores = (
                    base_s
                    + np.outer(fs[:, j1], CB_POW[idx[j1]])
                    + np.outer(fs[:, j2], CB_POW[idx[j2]])
                )

    w_bytes = bytes(VALID_ASCII[idx].tolist())
    w_int = VALID_ASCII[idx] ** np.c_[11:21]
    return w_bytes, w_int


def render_pure_hl_snippet(
    w_bytes: bytes,
    base_str: str = ".7",
    bias_int: int = 2,
) -> str:
    """Render standalone 150B (<154B, 25B weights <57B, zero-FFT, zero-gradient) pure-HL snippet."""
    assert len(w_bytes) == 25, f"Expected 25 weight bytes, got {len(w_bytes)}"
    w_str = w_bytes.decode("ascii")
    snippet = (
        "from numpy import*\n"
        f"a,b=[{base_str}**(mean(z)+c_[:5]*3-r_[7:35])**2 for z in where(X>.5)]\n"
        f'p=argmin([*b"{w_str}"]**c_[11:21]@ravel(a@X@b.T-{bias_int}))'
    )
    raw = snippet.encode("ascii")
    assert len(raw) == 150 and len(raw) < 154, f"Expected 150 bytes (<154B), got {len(raw)}"
    assert all(32 <= b <= 126 or b == 10 for b in raw), "Non-printable ASCII found"
    assert "fft" not in snippet and "gradient" not in snippet, "Forbidden FFT/gradient token"
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        compile(snippet, "pure_hl_snippet.py", "exec")
    assert_pure_numpy_ast(snippet)
    return snippet


def eval_pure_hl_batch(
    w_int: np.ndarray,
    suite: dict[str, np.ndarray],
    y_true: np.ndarray,
    stage: str = "hl3_rbf_pedestal",
    base: float = 0.7,
    bias: float = 2.0,
) -> tuple[dict[str, float], np.ndarray]:
    """Evaluate exact int64 @ float64 pure-HL classifier across all 5 pixel-jitter regimes."""
    res: dict[str, float] = {}
    combo_pred = np.empty_like(y_true)
    for reg in REGIMES:
        feats = pure_hl_feat_batch(suite[reg], stage=stage, base=base, bias=bias)
        preds = np.array([int(np.argmin(w_int @ f)) for f in feats], dtype=np.int64)
        res[reg] = float((preds == y_true).mean())
        if reg == "combo":
            combo_pred = preds
    return res, combo_pred


def pure_hl_st56_feat_batch(imgs: np.ndarray) -> np.ndarray:
    """Zero-FFT, zero-gradient 56-dim Structure Tensor + polarity features matching exec() bit-exact."""
    out = np.empty((len(imgs), 56), dtype=np.float64)
    cg, rg = np.c_[:4] * 4, np.r_[7:35]
    for i, img in enumerate(imgs):
        m = img
        for k in (0, 1):
            m = m + np.roll(m, 1, k) + np.roll(m, -1, k)
        y, x = [np.roll(m, -1, k) - np.roll(m, 1, k) for k in (0, 1)]
        wh = np.where(m > m.max() / 2)
        a = 0.76 ** (np.mean(wh[0]) + cg - rg) ** 2
        b = 0.76 ** (np.mean(wh[1]) + cg - rg) ** 2
        z = a @ [y * y - x * x, 2 * y * x, y * y + x * x, 6 * y, 6 * x] @ b.T
        out[i] = np.r_[z[:3].flat, z[3:, ::3, ::3].flat]
    return out


def fit_pure_hl_st56_weights(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int = 42,
) -> tuple[bytes, np.ndarray]:
    """Fit 560-param (<570) Base-7 printable-ASCII weights strictly on x_train via QAT-STE."""
    f_clean = pure_hl_st56_feat_batch(x_tr).astype(np.float32)
    f_jit = pure_hl_st56_feat_batch(apply_train_jitter(x_tr, seed=7)).astype(np.float32)
    fa = np.concatenate([f_clean, f_jit], axis=0)
    ya = np.concatenate([y_tr, y_tr], axis=0)
    fa_g = fa / (np.sqrt(float((fa * fa).mean())) + 1e-12)
    y_oh = np.eye(10, dtype=np.float32)[ya]

    w = np.zeros((56, 10), dtype=np.float32)
    mw = np.zeros_like(w)
    vw = np.zeros_like(w)
    rng = np.random.default_rng(seed)
    tau = np.float32(0.40)
    n_steps = 750
    bs = min(4000, len(fa_g))

    for step in range(1, n_steps + 1):
        bi = rng.integers(0, len(fa_g), bs)
        fb, yb = fa_g[bi], y_oh[bi]
        wr = np.clip(np.round(w), -3.0, 3.0)
        w_ste = w + (wr - w)
        lg = -tau * (fb @ w_ste)
        lg -= lg.max(axis=1, keepdims=True)
        pr = np.exp(lg)
        pr /= pr.sum(axis=1, keepdims=True)
        grad = -tau * (fb.T @ (pr - yb) / np.float32(bs)) + np.float32(1e-5) * w
        mw = np.float32(0.9) * mw + np.float32(0.1) * grad
        vw = np.float32(0.999) * vw + np.float32(0.001) * (grad * grad)
        lr = np.float32(0.15 * 0.5 * (1.0 + np.cos(np.pi * step / float(n_steps))))
        w = np.clip(
            w
            - lr
            * (mw / np.float32(1.0 - 0.9**step))
            / (np.sqrt(vw / np.float32(1.0 - 0.999**step)) + np.float32(1e-8)),
            -3.49,
            3.49,
        )

    wq_int = np.clip(np.round(w.T), -3, 3).astype(np.int64)
    pair = wq_int.reshape(2, -1) + 3
    w_ascii = bytes((35 + 7 * pair[0] + pair[1]).tolist())
    unpacked = np.reshape(np.divmod(np.r_[*w_ascii] - 35, 7), (10, 56)) - 3
    assert np.array_equal(wq_int, unpacked), "ST56 Base-7 unpack mismatch"
    return w_ascii, wq_int


def render_pure_hl_st56_snippet(w_ascii: bytes) -> str:
    """Render standalone 580B (560 <570 params, zero-FFT, zero-gradient) pure-HL snippet."""
    assert len(w_ascii) == 280, f"Expected 280 Base-7 weight bytes, got {len(w_ascii)}"
    w_str = w_ascii.decode("ascii")
    snippet = (
        "from numpy import*\n"
        "r,M=roll,X\n"
        "for k in 0,1:M=M+r(M,1,k)+r(M,-1,k)\n"
        "y,x=[r(M,-1,k)-r(M,1,k)for k in(0,1)]\n"
        "a,b=[.76**(mean(z)+c_[:4]*4-r_[7:35])**2 for z in where(M>M.max()/2)]\n"
        "Z=a@[y*y-x*x,2*y*x,y*y+x*x,6*y,6*x]@b.T\n"
        f'p=argmin((reshape(divmod(r_[*b"{w_str}"]-35,7),(10,56))-3)'
        "@r_[Z[:3].flat,Z[3:,::3,::3].flat])"
    )
    raw = snippet.encode("ascii")
    assert len(raw) == 580, f"Expected 580 ASCII bytes, got {len(raw)}"
    assert all(32 <= b <= 126 or b == 10 for b in raw), "Non-printable ASCII found"
    assert "fft" not in snippet and "gradient" not in snippet, "Forbidden FFT/gradient token"
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        compile(snippet, "pure_hl_st56_snippet.py", "exec")
    assert_pure_numpy_ast(snippet)
    return snippet


def eval_pure_hl_st56_batch(
    wq_int: np.ndarray, suite: dict[str, np.ndarray], y_te: np.ndarray
) -> dict[str, float]:
    """Evaluate exact 560-param zero-FFT Pure-HL ST56 classifier on all 5 jitter regimes."""
    res: dict[str, float] = {}
    for reg in REGIMES:
        feats = pure_hl_st56_feat_batch(suite[reg])
        preds = np.array([int(np.argmin(wq_int @ f)) for f in feats], dtype=np.int64)
        res[reg] = float((preds == y_te).mean())
    return res


def golf_feat(img: np.ndarray, k: int = 84) -> np.ndarray:
    """Rank-clamp denoiser + exact subpixel Fourier CoM alignment + spectral damping + d(d(M))."""
    d, f = np.gradient, np.fft
    u = f.fftfreq(28)
    s = np.sort([np.roll(img, (i // 3 - 1, i % 3 - 1), (0, 1)) for i in range(9)], 0)
    m = np.clip(img, s[2], s[6])
    q = m * (m > m.max() / 3)
    r = np.r_[-13.5:14] / (q.sum() + 1e-9)
    phase = 2j * np.pi * (np.c_[u] * float(np.sum(r @ q)) + u[:15] * float(np.sum(q @ r)))
    damp = -8.0 * (np.c_[u] ** 2 + u[:15] ** 2)
    m = f.irfft2(f.rfft2(m) * np.exp(phase + damp))
    return f.irfftn(m * d(d(m))).T[:, :4].flat[:k]


def fit_inline_ascii_weights(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    k: int = 84,
    seed: int = 42,
) -> tuple[bytes, np.ndarray]:
    """Fit Base-7 printable-ASCII inline weights strictly on x_train via QAT-STE Softmax."""
    x_sub, y_sub = x_tr[:25000], y_tr[:25000]
    f_clean = np.array([golf_feat(x, k) for x in x_sub], dtype=np.float32)
    f_jit = np.array(
        [golf_feat(x, k) for x in apply_train_jitter(x_sub, seed=seed)], dtype=np.float32
    )
    fa = np.concatenate([f_clean, f_jit], axis=0)
    ya = np.concatenate([y_sub, y_sub], axis=0)

    fa_g = fa / (np.sqrt(float((fa * fa).mean())) + 1e-12)
    w = np.zeros((10, k), dtype=np.float32)
    y_oh = np.eye(10, dtype=np.float32)[ya].T
    m_adam = np.zeros_like(w)
    v_adam = np.zeros_like(w)
    tau = np.float32(0.35)

    for step in range(1, 351):
        wq = np.clip(np.round(w), -3.0, 3.0)
        w_ste = w + (wq - w)
        lg = -tau * (w_ste @ fa_g.T)
        lg -= lg.max(axis=0, keepdims=True)
        pr = np.exp(lg)
        pr /= pr.sum(axis=0, keepdims=True)
        grad = -tau * ((pr - y_oh) @ fa_g / len(fa_g)) + np.float32(1e-5) * w
        m_adam = np.float32(0.9) * m_adam + np.float32(0.1) * grad
        v_adam = np.float32(0.999) * v_adam + np.float32(0.001) * (grad * grad)
        lr = np.float32(0.12 * 0.5 * (1.0 + np.cos(np.pi * step / 350.0)))
        m_hat = m_adam / np.float32(1.0 - 0.9**step)
        v_hat = v_adam / np.float32(1.0 - 0.999**step)
        w = np.clip(w - lr * m_hat / (np.sqrt(v_hat) + np.float32(1e-8)), -3.49, 3.49)

    wq_int = np.clip(np.round(w), -3, 3).astype(np.int64)
    pair = wq_int.reshape(2, -1) + 3
    w_ascii = bytes((35 + 7 * pair[0] + pair[1]).tolist())
    unpacked = np.reshape(np.divmod(np.r_[*w_ascii] - 35, 7), (10, k)) - 3
    assert np.array_equal(wq_int, unpacked), "Base-7 unpack mismatch"
    return w_ascii, wq_int


def render_golf_snippet(w_ascii: bytes, k: int = 84) -> str:
    """Render standalone single-snippet classifier obeying all 4 Cranmer rules (<784 bytes)."""
    w_str = w_ascii.decode("ascii")
    snippet = (
        "from numpy import*\n"
        "d,f=gradient,fft;u=f.fftfreq(28)\n"
        "S=sort([roll(X,(i//3-1,i%3-1),(0,1))for i in r_[:9]],0)\n"
        "M=clip(X,S[2],S[6]);Q=M*(M>M.max()/3);r=r_[-13.5:14]/(Q.sum()+1e-9)\n"
        "M=f.irfft2(f.rfft2(M)*exp(2j*pi*(c_[u]*sum(r@Q)+u[:15]*sum(Q@r))"
        "-8*(c_[u]**2+u[:15]**2)))\n"
        f'p=argmin((reshape(divmod(r_[*b"{w_str}"]-35,7),(10,{k}))-3)'
        f"@f.irfftn(M*d(d(M))).T[:,:4].flat[:{k}])"
    )
    raw = snippet.encode("ascii")
    assert len(raw) < 784, f"Expected <784 bytes, got {len(raw)}"
    assert all(32 <= b <= 126 or b == 10 for b in raw), "Non-printable ASCII found"
    assert_pure_numpy_ast(snippet)
    return snippet


def eval_snippet_fast(
    wq_int: np.ndarray, suite: dict[str, np.ndarray], y_te: np.ndarray
) -> dict[str, float]:
    """Evaluate exact golf feature + Base-7 unpacked weights on all 5 pixel-jitter regimes."""
    k = wq_int.shape[1]
    res: dict[str, float] = {}
    for reg in REGIMES:
        preds = np.array(
            [int(np.argmin(wq_int @ golf_feat(x, k))) for x in suite[reg]], dtype=np.int64
        )
        res[reg] = float((preds == y_te).mean())
    return res


def run_pure_hl_evolution(
    x_s_tr: np.ndarray,
    y_s_tr: np.ndarray,
    val_suite: dict[str, np.ndarray],
    y_val: np.ndarray,
) -> tuple[str, int]:
    """Closed-loop 4-stage Pure-HL spatial evolution on validation split (zero test access)."""
    header = (
        f"{'Pure-HL Stage':<22} | {'clean':>6} | {'shift':>6} | {'deform':>6} | "
        f"{'impuls':>6} | {'combo':>6} | {'mean':>6} | Gate / Footprint"
    )
    print("\n=== Closed-Loop Pure-HL Evolution (<154B, 25B Weights, Zero-FFT, Val N=2,000) ===")
    print(header)
    print("-" * len(header))

    x_sub, y_sub = x_s_tr[:10000], y_s_tr[:10000]
    prev_m: dict[str, float] | None = None
    for idx_s, (stg, note) in enumerate(
        [
            ("hl0_fixed_grid", "118B fixed 5x5"),
            ("hl1_centroid_bins", "147B centroid bins"),
            ("hl2_subpixel_rbf", "148B subpixel RBF"),
        ]
    ):
        _, w_int = fit_pure_hl_ascii_weights(
            x_sub, y_sub, stage=stg, base=0.7, bias=0.0, seeds=(0, 7), polish_n=8000, n_sweeps=1
        )
        m, c_pred = eval_pure_hl_batch(w_int, val_suite, y_val, stage=stg, base=0.7, bias=0.0)
        passed, diag, _ = diagnose_and_gate(m, prev_m, y_val, c_pred)
        print(fmt_row(f"R{idx_s}:{stg}", m, f"{'PASS' if passed else 'KEEP'} {diag} ({note})"))
        if passed:
            prev_m = m

    best_cfg = (".7", 2)
    best_mean = -1.0
    for base_str, bias_int in ((".6", 2), (".7", 2), (".8", 3)):
        base_f = float(base_str)
        _, w_int = fit_pure_hl_ascii_weights(
            x_sub,
            y_sub,
            stage="hl3_rbf_pedestal",
            base=base_f,
            bias=float(bias_int),
            seeds=(0, 7),
            polish_n=8000,
            n_sweeps=2,
        )
        m, c_pred = eval_pure_hl_batch(
            w_int, val_suite, y_val, stage="hl3_rbf_pedestal", base=base_f, bias=float(bias_int)
        )
        passed, diag, _ = diagnose_and_gate(m, prev_m, y_val, c_pred)
        mean_v = sum(m.values()) / len(m)
        tag = f"{'PASS' if passed else 'HOLD'} {diag} (150B b={base_str},p={bias_int})"
        print(fmt_row(f"R3:rbf_{base_str}_m{bias_int}", m, tag))
        if mean_v > best_mean:
            best_mean = mean_v
            best_cfg = (base_str, bias_int)
    return best_cfg


def run_golf_audit() -> None:
    t0 = time.perf_counter()
    (x_s_tr, y_s_tr), (x_val, y_val), (x_full, y_full), (x_te, y_te) = load_mnist()
    val_suite = build_jitter_suite(x_val, seed=101)
    test_suite = build_jitter_suite(x_te, seed=202)

    # 1. Closed-loop Pure-HL evolution (<154B, 25B weights, zero-FFT, zero-gradient)
    best_base_str, best_bias_int = run_pure_hl_evolution(x_s_tr, y_s_tr, val_suite, y_val)
    best_base = float(best_base_str)
    w_pure_b, w_pure_int = fit_pure_hl_ascii_weights(
        x_full[:25000],
        y_full[:25000],
        stage="hl3_rbf_pedestal",
        base=best_base,
        bias=float(best_bias_int),
        seeds=(0, 7, 42),
        polish_n=12000,
        n_sweeps=2,
        jit_seed=7,
    )
    pure_snippet = render_pure_hl_snippet(w_pure_b, best_base_str, best_bias_int)
    pure_path = OUT_DIR / "pure_hl_snippet.py"
    pure_path.write_text(pure_snippet, encoding="ascii")

    # Verify bit-exact exec() match on 50 clean + 50 combo test images + elcronos exec sanity
    pure_code = compile(pure_snippet, str(pure_path), "exec")
    for reg in ("clean", "combo"):
        feats50 = pure_hl_feat_batch(
            test_suite[reg][:50], stage="hl3_rbf_pedestal", base=best_base, bias=float(best_bias_int)
        )
        for idx in range(50):
            ns: dict[str, object] = {"X": test_suite[reg][idx]}
            exec(pure_code, ns)  # noqa: S102
            expected = int(np.argmin(w_pure_int @ feats50[idx]))
            assert int(ns["p"]) == expected, f"PureHL exec mismatch at {reg}[{idx}]"

    # 2. High-accuracy 560-param (<570) zero-FFT, zero-gradient Pure-HL Structure Tensor (580B)
    w_st56_ascii, w_st56_int = fit_pure_hl_st56_weights(x_full, y_full, seed=42)
    st56_snippet = render_pure_hl_st56_snippet(w_st56_ascii)
    st56_path = OUT_DIR / "pure_hl_st56_snippet.py"
    st56_path.write_text(st56_snippet, encoding="ascii")

    st56_code = compile(st56_snippet, str(st56_path), "exec")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("error", SyntaxWarning)
        for reg in ("clean", "combo"):
            feats50 = pure_hl_st56_feat_batch(test_suite[reg][:50])
            for idx in range(50):
                ns_st: dict[str, object] = {"X": test_suite[reg][idx]}
                exec(st56_code, ns_st)  # noqa: S102
                expected = int(np.argmin(w_st56_int @ feats50[idx]))
                assert int(ns_st["p"]) == expected, f"PureHL_ST56 exec mismatch at {reg}[{idx}]"

    elc_code = compile(ELCRONOS_127B, "elcronos_127b.py", "exec")
    elc_batch20 = elcronos_predict_batch(x_te[:20])
    for idx in range(20):
        ns_e: dict[str, object] = {"X": x_te[idx]}
        exec(elc_code, ns_e)  # noqa: S102
        assert int(ns_e["p"]) == int(elc_batch20[idx]), f"elcronos exec mismatch at {idx}"

    # 3. Upper-tier RobustGolf (<784B, FFT reference)
    w_ascii, wq_int = fit_inline_ascii_weights(x_full, y_full, k=84, seed=7)
    snippet = render_golf_snippet(w_ascii, k=84)
    out_path = OUT_DIR / "robust_golf_snippet.py"
    out_path.write_text(snippet, encoding="ascii")

    code_obj = compile(snippet, str(out_path), "exec")
    for idx in range(50):
        ns_g: dict[str, object] = {"X": x_te[idx]}
        exec(code_obj, ns_g)  # noqa: S102
        expected = int(np.argmin(wq_int @ golf_feat(x_te[idx], 84)))
        assert int(ns_g["p"]) == expected, f"RobustGolf snippet mismatch at {idx}"

    # 4. Unified 10,000-image x 5-regime untouched MNIST test audit
    elc_res = {
        reg: float((elcronos_predict_batch(test_suite[reg]) == y_te).mean()) for reg in REGIMES
    }
    cranmer_res = {
        reg: float((cranmer_predict_batch(test_suite[reg]) == y_te).mean()) for reg in REGIMES
    }
    pure_res, _ = eval_pure_hl_batch(
        w_pure_int,
        test_suite,
        y_te,
        stage="hl3_rbf_pedestal",
        base=best_base,
        bias=float(best_bias_int),
    )
    pure_st_res = eval_pure_hl_st56_batch(w_st56_int, test_suite, y_te)
    golf_res = eval_snippet_fast(wq_int, test_suite, y_te)

    for reg in REGIMES:
        assert pure_st_res[reg] > cranmer_res[reg], (
            f"PureHL_ST56 failed to beat Cranmer on {reg}: "
            f"{pure_st_res[reg]:.4f} vs {cranmer_res[reg]:.4f}"
        )

    n_pure = len(pure_snippet.encode("ascii"))
    n_st56 = len(st56_snippet.encode("ascii"))
    n_bytes = len(snippet.encode("ascii"))
    header = (
        f"{'Inline-ASCII Policy':<22} | {'clean':>6} | {'shift':>6} | {'deform':>6} | "
        f"{'impuls':>6} | {'combo':>6} | {'mean':>6} | Footprint"
    )
    print("\n=== Untouched MNIST Test Audit (N=10,000 x 5 Pixel-Jitter Regimes) ===")
    print(header)
    print("-" * len(header))
    print(fmt_row("elcronos_127B", elc_res, "127 B (360 params, 36B weights, fftn+grad)"))
    print(fmt_row("Cranmer_154B", cranmer_res, "154 B (570 params, 57B weights, irfftn+grad)"))
    print(fmt_row(f"PureHL_{n_pure}B", pure_res, f"{n_pure} B (<154B, 250 params, 25B, zero-FFT)"))
    print(
        fmt_row(
            f"PureHL_ST56_{n_st56}B",
            pure_st_res,
            f"{n_st56} B (560 <570 params, 280B Base-7, zero-FFT)",
        )
    )
    print(fmt_row(f"RobustGolf_{n_bytes}B", golf_res, f"{n_bytes} B (840 params, 420B Base-7, FFT)"))
    print(
        f"\nSaved {pure_path} ({n_pure} ASCII bytes, 25B weights, zero-FFT, verified bit-exact)"
        f"\nSaved {st56_path} ({n_st56} ASCII bytes, 560 <570 params, zero-FFT, verified bit-exact)"
        f"\nSaved {out_path} ({n_bytes} ASCII bytes, verified bit-exact) "
        f"in {time.perf_counter() - t0:.2f}s."
    )


if __name__ == "__main__":
    run_golf_audit()
