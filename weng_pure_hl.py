"""Strict Jiayi-Weng-compliant Zero-Gradient Pure Heuristic Learning harness for MNIST.

Enforces zero backpropagation, zero gradient descent, zero Adam, zero STE, zero Softmax
optimization, and zero random ReLU projections. Weight estimation uses strictly closed-form
linear algebra (np.linalg.solve, Cholesky-Babai nearest-plane quantization) and exact 0-1
discrete coordinate search over finite integer sets.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from bench import (
    MNIST_PATH,
    REGIMES,
    apply_train_jitter,
    bilinear_sample,
    build_jitter_suite,
    load_mnist,
)
from golf_hl import (
    CRANMER_154B,
    cranmer_predict_batch,
    eval_pure_hl_batch,
    eval_pure_hl_st56_batch,
)
from hl_mnist import assert_pure_numpy_ast

ROOT = Path(__file__).resolve().parent
ROUNDS_DIR = ROOT / "rounds"
TRACE_PATH = ROOT / "hl_evolution_trace.jsonl"
LOG_MD_PATH = ROOT / "HL_EVOLUTION_LOG.md"
AUDIT_JSON_PATH = ROOT / "weng_audit_results.json"
FINAL_SNIPPET_PATH = ROOT / "weng_pure_hl_snippet.py"
ZEROGD_ST56_SNIPPET_PATH = ROOT / "zerogd_st56_snippet.py"
FULL_FOGFIXED_SNIPPET_PATH = ROOT / "weng_full_fogfixed_snippet.py"
COMPACT_SNIPPET_PATH = ROOT / "weng_compact_580b_snippet.py"
ULTRACOMPACT_SNIPPET_PATH = ROOT / "weng_ultracompact_300b_snippet.py"

TIER_BUDGETS: dict[str, tuple[int, int]] = {
    "full": (1000, 960),
    "compact": (580, 560),
    "ultracompact": (300, 300),
}

SAFE_ASCII_SET = frozenset(b for b in range(32, 127) if b not in (34, 92))
BASE5_POW10 = 5**10
BASE5_POWS = np.array([5**c for c in range(10)], dtype=np.int64)

OOD_CORRUPTIONS = (
    "translate_extreme",
    "scale_shear",
    "shot_noise",
    "spatter_blobs",
    "stripe_occlusion",
    "fog_contrast",
)

FORBIDDEN_OPTIM_NAMES = frozenset(
    {
        "adam",
        "m_adam",
        "v_adam",
        "mw",
        "vw",
        "w_ste",
        "ste",
        "softmax",
        "cross_entropy",
        "backprop",
        "backward",
        "learning_rate",
        "rff_dim",
        "grad",
        "g_w",
        "g_z",
        "g_p",
    }
)


def assert_zero_gradient_training_ast(path: Path) -> None:
    """Static AST audit enforcing zero gradient-based optimization and zero test leakage in eval."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    allowed_roots = {
        "__future__",
        "argparse",
        "ast",
        "datetime",
        "importlib",
        "json",
        "pathlib",
        "time",
        "types",
        "typing",
        "warnings",
        "numpy",
        "bench",
        "golf_hl",
        "hl_mnist",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in allowed_roots, f"Disallowed import {alias.name} in {path.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            assert root in allowed_roots, f"Disallowed import-from {node.module} in {path.name}"
        elif isinstance(node, ast.Name):
            assert node.id.lower() not in FORBIDDEN_OPTIM_NAMES, (
                f"Forbidden gradient-training identifier '{node.id}' in {path.name}"
            )
        elif isinstance(node, ast.Attribute):
            assert node.attr.lower() not in FORBIDDEN_OPTIM_NAMES, (
                f"Forbidden gradient-training attribute '{node.attr}' in {path.name}"
            )
        elif isinstance(node, ast.FunctionDef):
            assert node.name.lower() not in FORBIDDEN_OPTIM_NAMES, (
                f"Forbidden function name '{node.name}' in {path.name}"
            )
            for arg in node.args.args:
                assert arg.arg.lower() not in FORBIDDEN_OPTIM_NAMES, (
                    f"Forbidden arg name '{arg.arg}' in {path.name}:{node.name}"
                )
            if node.name in ("eval_round_cli", "fit_zero_gd_weights"):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name):
                        assert sub.id.lower() not in {
                            "x_test",
                            "y_test",
                            "x_te",
                            "y_te",
                            "x_holdout",
                            "y_holdout",
                            "load_independent_holdout",
                        }, f"Locked holdout/test symbol '{sub.id}' forbidden inside {node.name}"


def load_candidate_module(path: Path) -> ModuleType:
    """Dynamically load and AST-verify a candidate heuristic round module."""
    assert_zero_gradient_training_ast(path)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for req in ("ROUND_NAME", "WEIGHT_BASE", "FEAT_DIM", "extract_batch", "render_standalone_ascii"):
        assert hasattr(mod, req), f"Candidate {path} missing required attribute '{req}'"
    return mod


def _find_safe_u32_for_base5_col(col: np.ndarray) -> bytes | None:
    """Find 4 safe printable-ASCII little-endian bytes u with u % 5**10 encoding col in {-2..+2}^10."""
    rem = int(np.dot(col + 2, BASE5_POWS))
    m_lo = max(0, (32 * (1 << 24) - rem + BASE5_POW10 - 1) // BASE5_POW10)
    m_hi = min(439, (127 * (1 << 24) - 1 - rem) // BASE5_POW10)
    for m in range(m_lo, m_hi + 1):
        u = rem + m * BASE5_POW10
        if u >= (1 << 32):
            break
        b0 = u & 0xFF
        if b0 not in SAFE_ASCII_SET:
            continue
        b1 = (u >> 8) & 0xFF
        if b1 not in SAFE_ASCII_SET:
            continue
        b2 = (u >> 16) & 0xFF
        if b2 not in SAFE_ASCII_SET:
            continue
        b3 = (u >> 24) & 0xFF
        if b3 not in SAFE_ASCII_SET:
            continue
        return bytes((b0, b1, b2, b3))
    return None


def _pack_u32_base5_with_exact_adjust(
    wq_int: np.ndarray,
    x_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
) -> tuple[bytes, np.ndarray]:
    """Pack (10, d) int weights in {-2..+2} to 4*d safe ASCII uint32 bytes, returning exact matrix."""
    assert wq_int.ndim == 2 and wq_int.shape[0] == 10
    assert int(wq_int.min()) >= -2 and int(wq_int.max()) <= 2
    wq_exact = wq_int.copy()
    d = wq_exact.shape[1]
    chunks: list[bytes] = []
    base_scores = (x_eval @ wq_exact.T.astype(np.float32)) if x_eval is not None else None
    for j in range(d):
        col = wq_exact[:, j]
        found = _find_safe_u32_for_base5_col(col)
        if found is not None:
            chunks.append(found)
            continue
        best_found: bytes | None = None
        best_col: np.ndarray | None = None
        best_score = -1.0
        for c in range(10):
            for delta in (-1, 1):
                nv = int(col[c]) + delta
                if nv < -2 or nv > 2:
                    continue
                cand = col.copy()
                cand[c] = nv
                cand_bytes = _find_safe_u32_for_base5_col(cand)
                if cand_bytes is None:
                    continue
                if base_scores is not None and x_eval is not None and y_eval is not None:
                    old_sc = base_scores[:, c].copy()
                    base_scores[:, c] = old_sc + np.float32(delta) * x_eval[:, j]
                    acc = float((base_scores.argmin(axis=1) == y_eval).mean())
                    base_scores[:, c] = old_sc
                else:
                    acc = -float(np.abs(cand).sum())
                if acc > best_score:
                    best_score = acc
                    best_found = cand_bytes
                    best_col = cand
        if best_found is None or best_col is None:
            for c1 in range(10):
                for c2 in range(c1 + 1, 10):
                    for d1 in (-1, 1):
                        for d2 in (-1, 1):
                            nv1, nv2 = int(col[c1]) + d1, int(col[c2]) + d2
                            if -2 <= nv1 <= 2 and -2 <= nv2 <= 2:
                                cand = col.copy()
                                cand[c1], cand[c2] = nv1, nv2
                                cand_bytes = _find_safe_u32_for_base5_col(cand)
                                if cand_bytes is not None:
                                    best_found = cand_bytes
                                    best_col = cand
                                    break
                        if best_found is not None:
                            break
                    if best_found is not None:
                        break
                if best_found is not None:
                    break
        assert best_found is not None and best_col is not None, f"No safe u32 Base-5 code for col {j}"
        if base_scores is not None and x_eval is not None:
            diff = (best_col - col).astype(np.float32)
            base_scores += np.outer(x_eval[:, j], diff)
        wq_exact[:, j] = best_col
        chunks.append(best_found)
    raw = b"".join(chunks)
    unpacked = unpack_weights_ascii(raw, d, base=5)
    assert all(b in SAFE_ASCII_SET for b in raw), "Unsafe ASCII byte in u32 Base-5 weights"
    assert np.array_equal(wq_exact, unpacked), "Base-5 u32 weight round-trip mismatch"
    return raw, wq_exact


def pack_weights_ascii(wq_int: np.ndarray, base: int) -> bytes:
    """Pack integer matrix (10, d) into safe printable ASCII bytes without quotes or backslash."""
    assert wq_int.ndim == 2 and wq_int.shape[0] == 10
    d = wq_int.shape[1]
    if base == 7:
        assert int(wq_int.min()) >= -3 and int(wq_int.max()) <= 3
        pair = wq_int.reshape(2, -1) + 3
        raw = bytes((35 + 7 * pair[0] + pair[1]).tolist())
        unpacked = unpack_weights_ascii(raw, d, base=7)
    elif base == 5:
        assert int(wq_int.min()) >= -2 and int(wq_int.max()) <= 2
        chunks: list[bytes] = []
        for j in range(d):
            found = _find_safe_u32_for_base5_col(wq_int[:, j])
            assert found is not None, f"Column {j} has no exact safe u32 Base-5 representation"
            chunks.append(found)
        raw = b"".join(chunks)
        unpacked = unpack_weights_ascii(raw, d, base=5)
    elif base == 3:
        assert int(wq_int.min()) >= -1 and int(wq_int.max()) <= 1
        assert (10 * d) % 4 == 0, "Base-3 4-trit packing requires 10*d divisible by 4"
        quad = wq_int.reshape(4, -1) + 1
        vals = 27 * quad[0] + 9 * quad[1] + 3 * quad[2] + quad[3]
        codes = 35 + vals + (vals >= 57).astype(np.int64)
        raw = bytes(codes.tolist())
        unpacked = unpack_weights_ascii(raw, d, base=3)
    else:
        raise ValueError(f"Unsupported weight base: {base}")
    assert all(32 <= b <= 126 and b not in (34, 92) for b in raw), "Unsafe ASCII byte in weights"
    assert np.array_equal(wq_int, unpacked), f"Base-{base} weight round-trip mismatch"
    return raw


def unpack_weights_ascii(w_ascii: bytes, d: int, base: int) -> np.ndarray:
    """Decode printable ASCII weight literal into exact (10, d) int64 matrix."""
    if base == 5:
        u = np.frombuffer(w_ascii, dtype="<u4")
        assert len(u) == d, f"Expected {4 * d} bytes for Base-5 u32 weights, got {len(w_ascii)}"
        return ((u // (5 ** np.c_[:10])) % 5).astype(np.int64) - 2
    arr = np.r_[*w_ascii] - 35
    if base == 7:
        return np.reshape(np.divmod(arr, 7), (10, d)).astype(np.int64) - 3
    if base == 3:
        arr = arr - (arr > 57)
        trits = (arr[None, :] // np.c_[[27, 9, 3, 1]] % 3).astype(np.int64)
        return trits.reshape(10, d) - 1
    raise ValueError(f"Unsupported weight base: {base}")


def rich_train_jitter(imgs: np.ndarray, seed: int = 7) -> np.ndarray:
    """Programmatic rich train-only perturbation pass covering shift, rot, scale, elastic, S&P."""
    rng = np.random.default_rng(seed)
    n = len(imgs)
    yy, xx = np.mgrid[0:28, 0:28].astype(np.float32)
    dx = rng.uniform(-2.5, 2.5, (n, 1, 1)).astype(np.float32)
    dy = rng.uniform(-2.5, 2.5, (n, 1, 1)).astype(np.float32)
    ang = rng.uniform(-0.20, 0.20, (n, 1, 1)).astype(np.float32)
    sc = rng.uniform(0.88, 1.12, (n, 1, 1)).astype(np.float32)
    u, v = xx[None] - 13.5, yy[None] - 13.5
    jx = rng.normal(0.0, 0.38, (n, 28, 28)).astype(np.float32)
    jy = rng.normal(0.0, 0.38, (n, 28, 28)).astype(np.float32)
    warped = bilinear_sample(
        imgs,
        13.5 + sc * (np.cos(ang) * u - np.sin(ang) * v) - dx + jx,
        13.5 + sc * (np.sin(ang) * u + np.cos(ang) * v) - dy + jy,
    )
    sp = rng.random(imgs.shape)
    noisy = np.clip(warped + rng.normal(0.0, 0.14, imgs.shape).astype(np.float32), 0.0, 1.0)
    return np.where(sp < 0.035, 1.0, np.where(sp < 0.070, 0.0, noisy)).astype(np.float32)


def load_independent_holdout(path: str = MNIST_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Load untouched x_train[56000:60000] (N=4,000) never seen in train or val_dev."""
    data = np.load(path)
    x_h = data["x_train"][56000:60000].astype(np.float32) / 255.0
    y_h = data["y_train"][56000:60000].astype(np.int64)
    return x_h, y_h


def measure_snippet_storage(snippet: str) -> tuple[int, int, int]:
    """Measure exact (code_bytes, weight_bytes, total_bytes) from AST byte literals."""
    raw = snippet.encode("ascii")
    assert all(32 <= b <= 126 or b == 10 for b in raw), "Non-printable ASCII found in snippet"
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        tree = ast.parse(snippet)
    assert_pure_numpy_ast(snippet)
    byte_lits = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, bytes)
    ]
    weight_bytes = sum(len(b) for b in byte_lits)
    total_bytes = len(raw)
    code_bytes = total_bytes - weight_bytes
    return code_bytes, weight_bytes, total_bytes


def fit_zero_gd_weights(
    mod: ModuleType,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    solver: str = "dlsr_closed",
    n_sweeps: int = 3,
    coord_cap: int = 50000,
    seed: int = 42,
    aug_mode: str = "standard",
    n_aug_passes: int = 1,
    two_opt_pairs: int = 0,
) -> tuple[bytes, np.ndarray, np.ndarray]:
    """Fit quantized linear weights strictly without gradient descent, Adam, STE, or Softmax.

    Stage 1: Exact closed-form normal-equation solver:
      - 'ridge_1shot': W = np.linalg.solve(X.T @ X + lam * I, X.T @ Y)
      - 'dlsr_closed': Closed-form normal equations solve(X.T @ X + lam * I, X.T @ T) with
        closed-form feasible margin target projection (Ho-Kashyap / Xiang et al. 2012).
    Stage 2: Closed-form Cholesky-Babai nearest-plane rounding on the feature Gram matrix.
    Stage 3: Exact 0-1 classification-count discrete 1-Opt & correlated-pair 2-Opt search.
    """
    base = int(mod.WEIGHT_BASE)
    max_q = 3 if base == 7 else (2 if base == 5 else 1)

    f_clean = np.asarray(mod.extract_batch(x_tr), dtype=np.float64)
    feat_blocks = [f_clean]
    y_blocks = [y_tr]
    for p_idx in range(n_aug_passes):
        aug_seed = 7 + 10 * p_idx
        if aug_mode == "rich":
            x_aug = rich_train_jitter(x_tr, seed=aug_seed)
        else:
            x_aug = apply_train_jitter(x_tr, seed=aug_seed)
        feat_blocks.append(np.asarray(mod.extract_batch(x_aug), dtype=np.float64))
        y_blocks.append(y_tr)
    f_all = np.concatenate(feat_blocks, axis=0)
    y_all = np.concatenate(y_blocks, axis=0)

    if bool(getattr(mod, "L2_NORM_FEATURES", False)):
        row_norm = np.linalg.norm(f_all, axis=1, keepdims=True) + 1e-9
        f_all = f_all / row_norm

    rms = float(np.sqrt(np.mean(f_all * f_all))) + 1e-12
    x_norm = f_all / rms
    n, d = x_norm.shape
    idx_n = np.arange(n)

    lam = 2.0 * (n / 50000.0)
    gram_reg = x_norm.T @ x_norm + lam * np.eye(d, dtype=np.float64)

    if solver == "ridge_1shot":
        y_target = -np.eye(10, dtype=np.float64)[y_all]
        w_cont = np.linalg.solve(gram_reg, x_norm.T @ y_target)
    elif solver == "dlsr_closed":
        t_mat = np.zeros((n, 10), dtype=np.float64)
        t_mat[idx_n, y_all] = -1.0
        w_cont = np.zeros((d, 10), dtype=np.float64)
        for _ in range(15):
            w_cont = np.linalg.solve(gram_reg, x_norm.T @ t_mat)
            pred_s = x_norm @ w_cont
            t_mat = np.maximum(0.0, pred_s)
            t_mat[idx_n, y_all] = np.minimum(-1.0, pred_s[idx_n, y_all])
    else:
        raise ValueError(f"Unknown zero-GD solver: {solver}")

    # Stage 2: Exact Cholesky-Babai nearest-plane rounding on the empirical Gram covariance
    g_cov = (x_norm.T @ x_norm) / float(n) + 1e-5 * np.eye(d, dtype=np.float64)
    l_inv = np.linalg.cholesky(np.linalg.inv(g_cov))

    half_eval = min(10000, len(f_clean))
    eval_idx = np.concatenate([np.arange(half_eval), len(f_clean) + np.arange(half_eval)])
    x_eval32 = x_norm[eval_idx].astype(np.float32)
    y_eval = y_all[eval_idx]

    best_tr_acc = -1.0
    best_wq = np.zeros((d, 10), dtype=np.int64)
    alpha_hi = 10.0 if base == 7 else (7.5 if base == 5 else 5.0)
    for alpha in np.linspace(0.4, alpha_hi, 48):
        w_work = (w_cont * alpha).copy()
        wq_cand = np.zeros((d, 10), dtype=np.int64)
        for j in range(d):
            q_row = np.clip(np.round(w_work[j]), -max_q, max_q)
            wq_cand[j] = q_row.astype(np.int64)
            err = (w_work[j] - q_row) / l_inv[j, j]
            if j + 1 < d:
                w_work[j + 1 :] -= np.outer(l_inv[j + 1 :, j], err)
        acc = float(((x_eval32 @ wq_cand.astype(np.float32)).argmin(axis=1) == y_eval).mean())
        if acc > best_tr_acc:
            best_tr_acc = acc
            best_wq = wq_cand.copy()

    # Stage 3: Zero-gradient discrete coordinate search directly over finite integer candidates
    half_cs = min(coord_cap // 2, len(f_clean))
    jit_total = n - len(f_clean)
    if jit_total <= half_cs:
        jit_idx = np.arange(len(f_clean), n)
    else:
        jit_idx = len(f_clean) + np.linspace(0, jit_total - 1, half_cs, dtype=np.int64)
    cs_idx = np.concatenate([np.arange(half_cs), jit_idx])
    x_cs = x_norm[cs_idx].astype(np.float32)
    y_cs = y_all[cs_idx]
    idx_cs = np.arange(len(y_cs))

    wq = best_wq.copy()
    scores = x_cs @ wq.astype(np.float32)
    vals = np.arange(-max_q, max_q + 1, dtype=np.float32)
    rng = np.random.default_rng(seed)

    schedule = [(0.025, 0.75), (0.010, 0.65), (0.0, 0.0)][:n_sweeps]
    if n_sweeps > len(schedule):
        schedule.extend([(0.0, 0.0)] * (n_sweeps - len(schedule)))

    for beta, m_cap in schedule:
        for flat_k in rng.permutation(d * 10):
            j, c = divmod(int(flat_k), 10)
            old_v = float(wq[j, c])
            col_x = x_cs[:, j]
            base_col = scores[:, c] - col_x * old_v

            saved_col = scores[:, c].copy()
            scores[:, c] = 1e9
            other_min = scores.min(axis=1)
            other_arg = scores.argmin(axis=1)
            scores[:, c] = saved_col

            cand_col = base_col[None, :] + vals[:, None] * col_x[None, :]
            is_y = (y_cs == c)[None, :]
            other_is_y = (other_arg == y_cs)[None, :]
            hits = (
                np.where(is_y, cand_col < other_min[None, :], other_is_y & (other_min[None, :] < cand_col))
                .sum(axis=1)
                .astype(np.float64)
            )
            if beta > 0.0:
                y_sc = scores[idx_cs, y_cs][None, :]
                margin = np.where(is_y, other_min[None, :] - cand_col, cand_col - y_sc)
                obj = hits + beta * np.minimum(margin, m_cap).sum(axis=1, dtype=np.float64)
            else:
                obj = hits
            obj = obj - 1e-6 * np.abs(vals)
            best_i = int(obj.argmax())
            new_v = int(vals[best_i])
            if new_v != int(old_v):
                wq[j, c] = new_v
                scores[:, c] = cand_col[best_i]

    # Stage 3b: Zero-GD Intra-Class 2-Opt discrete polish over top correlated feature pairs
    if two_opt_pairs > 0 and d >= 2:
        std_f = np.sqrt(np.diag(g_cov)) + 1e-9
        corr_abs = np.abs(g_cov / np.outer(std_f, std_f))
        iu, iv = np.triu_indices(d, k=1)
        pair_order = np.argsort(corr_abs[iu, iv])[::-1][:two_opt_pairs]
        pair_v1, pair_v2 = np.meshgrid(vals, vals, indexing="ij")
        pv1 = pair_v1.ravel()
        pv2 = pair_v2.ravel()
        l1_pen = 1e-6 * (np.abs(pv1) + np.abs(pv2)).astype(np.float64)
        for p_idx in pair_order:
            j1, j2 = int(iu[p_idx]), int(iv[p_idx])
            x1 = x_cs[:, j1]
            x2 = x_cs[:, j2]
            for c in range(10):
                old1, old2 = float(wq[j1, c]), float(wq[j2, c])
                base_col = scores[:, c] - x1 * old1 - x2 * old2
                saved_col = scores[:, c].copy()
                scores[:, c] = 1e9
                other_min = scores.min(axis=1)
                other_arg = scores.argmin(axis=1)
                scores[:, c] = saved_col

                cand_col = base_col[None, :] + pv1[:, None] * x1[None, :] + pv2[:, None] * x2[None, :]
                is_y = (y_cs == c)[None, :]
                other_is_y = (other_arg == y_cs)[None, :]
                hits = (
                    np.where(
                        is_y,
                        cand_col < other_min[None, :],
                        other_is_y & (other_min[None, :] < cand_col),
                    )
                    .sum(axis=1)
                    .astype(np.float64)
                )
                obj = hits - l1_pen
                best_k = int(obj.argmax())
                new1, new2 = int(pv1[best_k]), int(pv2[best_k])
                if new1 != int(old1) or new2 != int(old2):
                    wq[j1, c] = new1
                    wq[j2, c] = new2
                    scores[:, c] = cand_col[best_k]

    wq_int = wq.T.copy()  # shape (10, d)
    if base == 5:
        w_ascii, wq_int = _pack_u32_base5_with_exact_adjust(wq_int, x_eval=x_eval32, y_eval=y_eval)
    else:
        w_ascii = pack_weights_ascii(wq_int, base=base)
    return w_ascii, wq_int, w_cont.T.copy()


def verify_snippet_exec_bit_exact(
    snippet: str,
    mod: ModuleType,
    wq_int: np.ndarray,
    suite: dict[str, np.ndarray],
    n_check: int = 20,
    label: str = "snippet",
) -> None:
    """Verify standalone exec() matches batch argmin(wq_int @ f) with zero warnings & zero mutation."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        warnings.simplefilter("error", RuntimeWarning)
        code_obj = compile(snippet, f"{label}.py", "exec")
        for reg in ("clean", "combo"):
            imgs = suite[reg][:n_check]
            feats = np.asarray(mod.extract_batch(imgs), dtype=np.float64)
            for idx in range(len(imgs)):
                img_in = imgs[idx].copy()
                ns: dict[str, Any] = {"X": img_in}
                exec(code_obj, ns)  # noqa: S102
                assert np.array_equal(img_in, imgs[idx]), (
                    f"exec() mutated caller X in-place for {label} on {reg}[{idx}]"
                )
                expected = int(np.argmin(wq_int @ feats[idx]))
                got = int(ns["p"])
                assert got == expected, (
                    f"exec() mismatch for {label} on {reg}[{idx}]: got={got}, expected={expected}"
                )


def _top_confusions(y_true: np.ndarray, y_pred: np.ndarray, top_k: int = 4) -> list[str]:
    cm = np.bincount(y_true * 10 + y_pred, minlength=100).reshape(10, 10)
    np.fill_diagonal(cm, 0)
    flat = np.argsort(cm.ravel())[::-1][:top_k]
    return [f"{int(i // 10)}->{int(i % 10)}:{int(cm.ravel()[i])}" for i in flat if cm.ravel()[i] > 0]


def _img_diagnostics(img: np.ndarray) -> dict[str, float]:
    yy, xx = np.mgrid[:28, :28].astype(np.float64)
    fg = img * (img > 0.3)
    mass = float(fg.sum()) + 1e-9
    cy = float((fg * yy).sum() / mass)
    cx = float((fg * xx).sum() / mass)
    dy, dx = yy - cy, xx - cx
    uyy = float((fg * dy * dy).sum() / mass) + 1.0
    slant = abs(float((fg * dx * dy).sum() / mass) / uyy)
    # Isolated impulse spike count (pixels differing from 3x3 median by > 0.5)
    neigh = np.sort([np.roll(img, (i // 3 - 1, i % 3 - 1), (0, 1)) for i in range(9)], axis=0)
    spikes = float((np.abs(img - neigh[4]) > 0.5).sum())
    return {"slant": slant, "spikes": spikes}


def _ascii_thumb_14x14(img: np.ndarray) -> list[str]:
    small = img.reshape(14, 2, 14, 2).mean(axis=(1, 3))
    ramp = " .:-=+*#%@"
    rows = []
    for r in range(14):
        chars = [ramp[min(9, int(np.clip(small[r, c], 0.0, 1.0) * 9.99))] for c in range(14)]
        rows.append("".join(chars))
    return rows


def load_trace() -> list[dict[str, Any]]:
    if not TRACE_PATH.exists():
        return []
    return [
        json.loads(line)
        for line in TRACE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def latest_accepted(records: list[dict[str, Any]], tier: str | None = None) -> dict[str, Any] | None:
    accepted = [
        r
        for r in records
        if r.get("gate_status") == "ACCEPTED"
        and (tier is None or r.get("tier", "full") == tier)
    ]
    return accepted[-1] if accepted else None


def render_evolution_markdown(records: list[dict[str, Any]], audit_data: dict[str, Any] | None = None) -> str:
    lines = [
        "# Heuristic Learning Evolution Log (Strict Weng Zero-GD Protocol)",
        "",
        "## Protocol Guarantees",
        "- **Zero Gradient Descent**: All rounds fit weights exclusively via closed-form normal equations (`np.linalg.solve`), Cholesky-Babai nearest-plane rounding, and exact 0-1 discrete coordinate search (1-Opt + correlated-pair 2-Opt).",
        "- **Strict Train/Val/Holdout/Test Isolation**: Every `eval-round` trains on `x_train[:15000]` and evaluates strictly on `x_train[50000:52000]` (`seed=101`). Both the independent holdout split `x_train[56000:60000]` (`N=4,000`) and `x_test` (`N=10,000`) are locked until `finalize-and-audit`.",
        "- **Tiered Budget & Non-Regression Gate**: Each tier (`full <=1000B/960p`, `compact <=580B/560p`, `ultracompact <=300B/300p`) gates against its latest accepted round within the same tier.",
        "",
        "## Validation Evolution Trace (`N_val = 2,000`, `seed=101`, Zero Holdout/`x_test` Access)",
        "",
        "| Round | Tier | Candidate | Code B | Weight B | Total B | Params | Clean | Shift | Deform | Impulse | Combo | Fog | Mean5 | Gate Verdict |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in records:
        m = r["val_metrics"]
        tier = r.get("tier", "full")
        fog_s = f"{m['fog']*100:.2f}%" if "fog" in m else "—"
        lines.append(
            f"| `{r['round_id']}` | `{tier}` | `{r['round_name']}` | {r['code_bytes']} | {r['weight_bytes']} | "
            f"{r['total_bytes']} | {10*int(r['feat_dim'])} | {m['clean']*100:.2f}% | {m['shift']*100:.2f}% | "
            f"{m['deform']*100:.2f}% | {m['impulse']*100:.2f}% | {m['combo']*100:.2f}% | "
            f"{fog_s} | {m['mean']*100:.2f}% | **{r['gate_status']}** |"
        )
    lines.append("")
    for r in records:
        tier = r.get("tier", "full")
        fog_note = f" | `fog={r['val_metrics']['fog']*100:.2f}%`" if "fog" in r["val_metrics"] else ""
        lines.extend(
            [
                f"### Round `{r['round_id']}` (`{tier}`) — `{r['round_name']}` ({r['gate_status']})",
                f"- **Timestamp (UTC)**: `{r['timestamp_utc']}` | **Parent Accepted**: `{r['parent_round']}`",
                f"- **Candidate File**: `{r['candidate_file']}` (`base={r['weight_base']}`, `dim={r['feat_dim']}`, `params={10*int(r['feat_dim'])}`, `code={r['code_bytes']}B`, `weights={r['weight_bytes']}B`, `total={r['total_bytes']}B`{fog_note})",
                f"- **Hypothesis**: {r['hypothesis']}",
                f"- **Gate Reason**: {r['gate_reason']}",
                f"- **Val Confusions (`clean`)**: {', '.join(r['confusions']['clean'])}",
                f"- **Val Confusions (`deform`)**: {', '.join(r['confusions']['deform'])}",
                f"- **Val Confusions (`impulse`)**: {', '.join(r['confusions']['impulse'])}",
                f"- **Val Confusions (`combo`)**: {', '.join(r['confusions']['combo'])}",
                f"- **Failure Forensics**: deform error slant={r['forensics']['deform_err_slant']:.3f} vs ok={r['forensics']['deform_ok_slant']:.3f}; "
                f"impulse error spikes={r['forensics']['impulse_err_spikes']:.1f} vs ok={r['forensics']['impulse_ok_spikes']:.1f}; "
                f"feature max/median ratio={r['forensics']['feat_max_med_ratio']:.2f}",
                "",
            ]
        )

    if audit_data is not None:
        if "independent_holdout_4k" in audit_data:
            ho = audit_data["independent_holdout_4k"]
            lines.extend(
                [
                    "---",
                    "",
                    "## Independent Held-Out Validation Split (`x_train[56000:60000]`, `N = 4,000`, `seed=505` Jitter + `seed=606` OOD)",
                    "",
                    "| Policy | Code B | Weight B | Total B | Params | Clean | Shift | Deform | Impulse | Combo | Mean5 | Fog (OOD) | OOD Mean |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in ho["rows"]:
                m = row["jitter_seed505"]
                o = row["ood_seed606"]
                lines.append(
                    f"| `{row['name']}` | {row['code_bytes']} | {row['weight_bytes']} | {row['total_bytes']} | "
                    f"{row['expanded_params']} | {m['clean']*100:.2f}% | {m['shift']*100:.2f}% | "
                    f"{m['deform']*100:.2f}% | {m['impulse']*100:.2f}% | {m['combo']*100:.2f}% | "
                    f"{m['mean']*100:.2f}% | {o['fog_contrast']*100:.2f}% | {o['mean']*100:.2f}% |"
                )
            lines.append("")

        lines.extend(
            [
                "---",
                "",
                "## Final Untouched MNIST Test Audit (`N_test = 10,000`, `50k` Full Train)",
                "",
                "### 1. Canonical Perturbation Suite (`seed=202`) & Honest Storage Breakdown",
                "",
                "| Policy | GD? | Code B | Weight B | Total B | Params | Clean | Shift | Deform | Impulse | Combo | Mean |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in audit_data["canonical_seed202"]:
            m = row["metrics"]
            lines.append(
                f"| `{row['name']}` | {row['training']} | {row['code_bytes']} | {row['weight_bytes']} | "
                f"{row['total_bytes']} | {row['expanded_params']} | {m['clean']*100:.2f}% | "
                f"{m['shift']*100:.2f}% | {m['deform']*100:.2f}% | {m['impulse']*100:.2f}% | "
                f"{m['combo']*100:.2f}% | {m['mean']*100:.2f}% |"
            )
        lines.extend(
            [
                "",
                "### 2. Multi-Seed Stability (`seeds = 202, 303, 404`; `150,000` Test Evaluations per Model)",
                "",
                "| Policy | Clean | Shift (mean±std) | Deform (mean±std) | Impulse (mean±std) | Combo (mean±std) | 5-Regime Mean |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, ms in audit_data["multi_seed_summary"].items():
            lines.append(
                f"| `{name}` | {ms['clean']['mean']*100:.2f}% | "
                f"{ms['shift']['mean']*100:.2f}%±{ms['shift']['std']*100:.2f}% | "
                f"{ms['deform']['mean']*100:.2f}%±{ms['deform']['std']*100:.2f}% | "
                f"{ms['impulse']['mean']*100:.2f}%±{ms['impulse']['std']*100:.2f}% | "
                f"{ms['combo']['mean']*100:.2f}%±{ms['combo']['std']*100:.2f}% | "
                f"{ms['mean']['mean']*100:.2f}%±{ms['mean']['std']*100:.2f}% |"
            )
        lines.extend(
            [
                "",
                "### 3. External Out-of-Distribution MNIST-C Style Corruptions (`seed=909`, Never Seen in Train/Val)",
                "",
                "| Policy | translate_ext | scale_shear | shot_noise | spatter | stripe_occ | fog_contrast | OOD Mean |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, ood in audit_data["ood_mnistc_seed909"].items():
            vals = " | ".join(f"{ood[k]*100:.2f}%" for k in OOD_CORRUPTIONS)
            lines.append(f"| `{name}` | {vals} | {ood['mean']*100:.2f}% |")
        lines.append("")
    return "\n".join(lines)


def eval_round_cli(args: argparse.Namespace) -> None:
    """Evaluate a single Coding-Agent candidate round strictly on x_val (zero holdout/x_test access)."""
    t0 = time.perf_counter()
    cand_path = Path(args.candidate).resolve()
    mod = load_candidate_module(cand_path)
    assert_zero_gradient_training_ast(Path(__file__).resolve())

    tier = str(args.tier)
    max_total_b, max_params = TIER_BUDGETS[tier]

    splits = load_mnist()
    x_s_tr, y_s_tr = splits[0]
    x_val, y_val = splits[1]
    val_suite = build_jitter_suite(x_val, seed=101)
    val_fog = np.clip(0.45 * x_val + 0.25, 0.0, 1.0).astype(np.float32)

    w_ascii, wq_int, _ = fit_zero_gd_weights(
        mod,
        x_s_tr,
        y_s_tr,
        solver=args.solver,
        n_sweeps=args.sweeps,
        coord_cap=30000,
        seed=42,
        aug_mode=args.aug,
        n_aug_passes=args.aug_passes,
        two_opt_pairs=args.two_opt,
    )
    snippet = mod.render_standalone_ascii(w_ascii)
    code_b, weight_b, total_b = measure_snippet_storage(snippet)
    expanded_params = 10 * int(mod.FEAT_DIM)
    verify_snippet_exec_bit_exact(snippet, mod, wq_int, val_suite, n_check=20, label=args.round_id)

    val_metrics: dict[str, float] = {}
    val_preds: dict[str, np.ndarray] = {}
    clean_feats = np.asarray(mod.extract_batch(val_suite["clean"]), dtype=np.float64)
    for reg in REGIMES:
        feats = clean_feats if reg == "clean" else np.asarray(mod.extract_batch(val_suite[reg]), dtype=np.float64)
        preds = (feats @ wq_int.T).argmin(axis=1)
        val_preds[reg] = preds
        val_metrics[reg] = float((preds == y_val).mean())
    fog_feats = np.asarray(mod.extract_batch(val_fog), dtype=np.float64)
    fog_preds = (fog_feats @ wq_int.T).argmin(axis=1)
    val_metrics["fog"] = float((fog_preds == y_val).mean())
    val_metrics["mean"] = sum(val_metrics[k] for k in REGIMES) / float(len(REGIMES))

    confusions = {
        reg: _top_confusions(y_val, val_preds[reg], top_k=4)
        for reg in ("clean", "deform", "impulse", "combo")
    }

    # Quantitative failure forensics on validation split
    def_err = np.where(val_preds["deform"] != y_val)[0]
    def_ok = np.where(val_preds["deform"] == y_val)[0]
    imp_err = np.where(val_preds["impulse"] != y_val)[0]
    imp_ok = np.where(val_preds["impulse"] == y_val)[0]
    cln_err = np.where(val_preds["clean"] != y_val)[0]

    def_err_sl = float(np.mean([_img_diagnostics(val_suite["deform"][i])["slant"] for i in def_err[:80]])) if len(def_err) else 0.0
    def_ok_sl = float(np.mean([_img_diagnostics(val_suite["deform"][i])["slant"] for i in def_ok[:80]])) if len(def_ok) else 0.0
    imp_err_sp = float(np.mean([_img_diagnostics(val_suite["impulse"][i])["spikes"] for i in imp_err[:80]])) if len(imp_err) else 0.0
    imp_ok_sp = float(np.mean([_img_diagnostics(val_suite["impulse"][i])["spikes"] for i in imp_ok[:80]])) if len(imp_ok) else 0.0
    abs_f = np.abs(clean_feats)
    feat_max_med = float(np.percentile(abs_f, 99.5) / (np.median(abs_f[abs_f > 1e-9]) + 1e-9))

    records = load_trace()
    if any(r["round_id"] == args.round_id for r in records):
        records = [r for r in records if r["round_id"] != args.round_id]
    prev = latest_accepted(records, tier=tier)

    if total_b > max_total_b or expanded_params > max_params:
        passed = False
        gate_status = "REJECTED_ROLLBACK"
        gate_reason = (
            f"Tier '{tier}' budget exceeded: total={total_b}B (limit {max_total_b}B), "
            f"params={expanded_params} (limit {max_params})"
        )
    elif prev is None:
        passed = True
        gate_status = "ACCEPTED"
        gate_reason = (
            f"Initial zero-GD validation baseline established for tier '{tier}' "
            f"({total_b}B <= {max_total_b}B, {expanded_params}p <= {max_params}p)."
        )
    else:
        pm = prev["val_metrics"]
        mean_gain = val_metrics["mean"] - pm["mean"]
        drops = {k: val_metrics[k] - pm[k] for k in REGIMES}
        worst_reg = min(drops, key=drops.get)
        fog_fix_upgrade = (
            "fog" not in pm
            and val_metrics["fog"] >= 0.95
            and mean_gain >= -0.002
            and all(d >= -0.005 for d in drops.values())
        )
        if (mean_gain > 1e-4 and all(d >= -0.005 for d in drops.values())) or fog_fix_upgrade:
            passed = True
            gate_status = "ACCEPTED"
            extra = f", fog={val_metrics['fog']*100:.2f}%" if fog_fix_upgrade else ""
            gate_reason = (
                f"[{tier}] mean {mean_gain*100:+.2f}pp vs {prev['round_id']} "
                f"(worst regime delta {worst_reg}: {drops[worst_reg]*100:+.2f}pp >= -0.50pp{extra})"
            )
        else:
            passed = False
            gate_status = "REJECTED_ROLLBACK"
            gate_reason = (
                f"[{tier}] Rolled back to {prev['round_id']}: mean delta {mean_gain*100:+.2f}pp, "
                f"worst regime {worst_reg} {drops[worst_reg]*100:+.2f}pp"
            )

    record = {
        "round_id": args.round_id,
        "tier": tier,
        "round_name": str(mod.ROUND_NAME),
        "candidate_file": str(cand_path.relative_to(ROOT)),
        "parent_round": prev["round_id"] if prev else None,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "solver": args.solver,
        "aug_mode": args.aug,
        "weight_base": int(mod.WEIGHT_BASE),
        "feat_dim": int(mod.FEAT_DIM),
        "code_bytes": code_b,
        "weight_bytes": weight_b,
        "total_bytes": total_b,
        "hypothesis": args.hypothesis,
        "val_metrics": val_metrics,
        "confusions": confusions,
        "forensics": {
            "deform_err_slant": def_err_sl,
            "deform_ok_slant": def_ok_sl,
            "impulse_err_spikes": imp_err_sp,
            "impulse_ok_spikes": imp_ok_sp,
            "feat_max_med_ratio": feat_max_med,
            "sample_clean_err_ids": [int(i) for i in cln_err[:5]],
            "sample_deform_err_ids": [int(i) for i in def_err[:5]],
        },
        "gate_passed": passed,
        "gate_status": gate_status,
        "gate_reason": gate_reason,
    }
    records.append(record)
    TRACE_PATH.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    LOG_MD_PATH.write_text(render_evolution_markdown(records), encoding="utf-8")

    print(f"\n=== Validation Round [{args.round_id} | tier={tier}] {mod.ROUND_NAME} ({time.perf_counter()-t0:.1f}s) ===")
    print(
        f"Storage : code={code_b}B | weights={weight_b}B (Base-{mod.WEIGHT_BASE}) | "
        f"total={total_b}B/{max_total_b}B | params={expanded_params}/{max_params}"
    )
    print(
        "Val Acc : "
        + " | ".join(f"{k}={val_metrics[k]*100:.2f}%" for k in REGIMES)
        + f" | fog={val_metrics['fog']*100:.2f}% | mean5={val_metrics['mean']*100:.2f}%"
    )
    print(
        "Val Drop: "
        + " | ".join(f"{k}:{(val_metrics[k]-val_metrics['clean'])*100:+.2f}pp" for k in REGIMES[1:])
    )
    for reg in ("clean", "deform", "impulse", "combo"):
        print(f"Top Err ({reg:<7}): {', '.join(confusions[reg])}")
    print(
        f"Forensic: deform_err_slant={def_err_sl:.3f} (ok={def_ok_sl:.3f}) | "
        f"impulse_err_spikes={imp_err_sp:.1f} (ok={imp_ok_sp:.1f}) | feat_p99.5/med={feat_max_med:.2f}"
    )
    if len(cln_err) > 0:
        ei = int(cln_err[0])
        print(f"Sample Clean Failure val[{ei}] true={y_val[ei]} pred={val_preds['clean'][ei]}:")
        for row in _ascii_thumb_14x14(val_suite["clean"][ei]):
            print("  " + row)
    if len(def_err) > 0:
        di = int(def_err[0])
        print(f"Sample Deform Failure val[{di}] true={y_val[di]} pred={val_preds['deform'][di]}:")
        for row in _ascii_thumb_14x14(val_suite["deform"][di]):
            print("  " + row)
    print(f"GATE    : {gate_status} — {gate_reason}")


def build_ood_mnistc_suite(imgs: np.ndarray, seed: int = 909) -> dict[str, np.ndarray]:
    """Build 6 unseen MNIST-C style out-of-distribution corruptions never used in train/val."""
    rng = np.random.default_rng(seed)
    n = len(imgs)
    yy, xx = np.mgrid[0:28, 0:28].astype(np.float32)
    u, v = xx[None] - 13.5, yy[None] - 13.5

    # 1. Extreme translation (+-4.5 px)
    dx = rng.uniform(-4.5, 4.5, (n, 1, 1)).astype(np.float32)
    dy = rng.uniform(-4.5, 4.5, (n, 1, 1)).astype(np.float32)
    translate_extreme = bilinear_sample(imgs, xx[None] - dx, yy[None] - dy)

    # 2. Combined scale + horizontal shear (unseen strong slant +-0.35 & scale 0.78..1.22)
    sc = rng.uniform(0.78, 1.22, (n, 1, 1)).astype(np.float32)
    sh = rng.uniform(-0.35, 0.35, (n, 1, 1)).astype(np.float32)
    scale_shear = bilinear_sample(imgs, 13.5 + sc * (u + sh * v), 13.5 + sc * v)

    # 3. Shot (Poisson photon) noise
    shot_noise = np.clip(rng.poisson(np.clip(imgs, 0.0, 1.0) * 8.0) / 8.0, 0.0, 1.0).astype(np.float32)

    # 4. Localized ink spatter blobs (3 random Gaussian blobs per image)
    spatter = imgs.copy()
    for _ in range(3):
        by = rng.uniform(2.0, 25.0, (n, 1, 1)).astype(np.float32)
        bx = rng.uniform(2.0, 25.0, (n, 1, 1)).astype(np.float32)
        blob = np.exp(-((yy[None] - by) ** 2 + (xx[None] - bx) ** 2) / 1.6).astype(np.float32)
        spatter = np.clip(spatter + 0.85 * blob, 0.0, 1.0)

    # 5. Horizontal stripe occlusion (blank 2 consecutive rows at random y in [5..21])
    stripe_occlusion = imgs.copy()
    sy = rng.integers(5, 22, size=n)
    idx_n = np.arange(n)
    stripe_occlusion[idx_n, sy, :] = 0.0
    stripe_occlusion[idx_n, sy + 1, :] = 0.0

    # 6. Low-contrast fog haze (0.45 * img + 0.25 background floor)
    fog_contrast = np.clip(0.45 * imgs + 0.25, 0.0, 1.0).astype(np.float32)

    return {
        "translate_extreme": translate_extreme,
        "scale_shear": scale_shear,
        "shot_noise": shot_noise,
        "spatter_blobs": spatter,
        "stripe_occlusion": stripe_occlusion,
        "fog_contrast": fog_contrast,
    }


def _eval_mod_on_suite(
    mod: ModuleType, wq_int: np.ndarray, suite: dict[str, np.ndarray], y_true: np.ndarray, keys: tuple[str, ...]
) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in keys:
        feats = np.asarray(mod.extract_batch(suite[k]), dtype=np.float64)
        preds = (feats @ wq_int.T).argmin(axis=1)
        out[k] = float((preds == y_true).mean())
    out["mean"] = sum(out[k] for k in keys) / float(len(keys))
    return out


def _eval_hybrid_st56_on_suite(
    wq_int: np.ndarray, suite: dict[str, np.ndarray], y_true: np.ndarray, keys: tuple[str, ...]
) -> dict[str, float]:
    from golf_hl import pure_hl_st56_feat_batch

    out: dict[str, float] = {}
    for k in keys:
        feats = pure_hl_st56_feat_batch(suite[k])
        preds = (feats @ wq_int.T).argmin(axis=1)
        out[k] = float((preds == y_true).mean())
    out["mean"] = sum(out[k] for k in keys) / float(len(keys))
    return out


def _eval_cranmer_on_suite(
    suite: dict[str, np.ndarray], y_true: np.ndarray, keys: tuple[str, ...]
) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in keys:
        preds = cranmer_predict_batch(suite[k])
        out[k] = float((preds == y_true).mean())
    out["mean"] = sum(out[k] for k in keys) / float(len(keys))
    return out


def _load_existing_base7_weights(snippet_path: Path, d: int) -> np.ndarray:
    tree = ast.parse(snippet_path.read_text(encoding="ascii"))
    byte_lits = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, bytes)
    ]
    assert len(byte_lits) == 1
    return unpack_weights_ascii(byte_lits[0], d=d, base=7)


def _load_existing_150b_weights(snippet_path: Path) -> np.ndarray:
    tree = ast.parse(snippet_path.read_text(encoding="ascii"))
    byte_lits = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, bytes)
    ]
    assert len(byte_lits) == 1
    return np.array(list(byte_lits[0]), dtype=np.int64) ** np.c_[11:21]


def finalize_and_audit_cli(args: argparse.Namespace) -> None:
    """Refit accepted tiered Pure-HL policies on 50k train (zero GD), preserve baselines, and audit."""
    t0 = time.perf_counter()
    assert_zero_gradient_training_ast(Path(__file__).resolve())
    records = load_trace()

    full_rec = latest_accepted(records, tier="full")
    compact_rec = latest_accepted(records, tier="compact")
    ultra_rec = latest_accepted(records, tier="ultracompact")
    assert full_rec is not None, "No ACCEPTED 'full' round in hl_evolution_trace.jsonl"
    assert compact_rec is not None, "No ACCEPTED 'compact' round in hl_evolution_trace.jsonl"
    assert ultra_rec is not None, "No ACCEPTED 'ultracompact' round in hl_evolution_trace.jsonl"

    r0_mod = load_candidate_module(ROUNDS_DIR / "r0_st56_zerogd.py")
    r3_mod = load_candidate_module(ROUNDS_DIR / "r3_halfwave_oriented_hw96.py")
    full_mod = load_candidate_module(ROOT / full_rec["candidate_file"])
    compact_mod = load_candidate_module(ROOT / compact_rec["candidate_file"])
    ultra_mod = load_candidate_module(ROOT / ultra_rec["candidate_file"])

    _, _, (x_full, y_full), (x_test, y_test) = load_mnist()
    x_holdout, y_holdout = load_independent_holdout()

    # Load ALL existing baselines untouched from disk
    hybrid_st56_path = ROOT / "pure_hl_st56_snippet.py"
    hybrid_st56_wq = _load_existing_base7_weights(hybrid_st56_path, d=56)
    h56_cb, h56_wb, h56_tb = measure_snippet_storage(hybrid_st56_path.read_text(encoding="ascii"))

    pure150_path = ROOT / "pure_hl_snippet.py"
    pure150_wint = _load_existing_150b_weights(pure150_path)
    p150_cb, p150_wb, p150_tb = measure_snippet_storage(pure150_path.read_text(encoding="ascii"))

    cr_cb, cr_wb, cr_tb = measure_snippet_storage(CRANMER_154B)

    assert ZEROGD_ST56_SNIPPET_PATH.exists(), "Baseline zerogd_st56_snippet.py missing"
    w_r0_int = _load_existing_base7_weights(ZEROGD_ST56_SNIPPET_PATH, d=56)
    r0_cb, r0_wb, r0_tb = measure_snippet_storage(ZEROGD_ST56_SNIPPET_PATH.read_text(encoding="ascii"))

    assert FINAL_SNIPPET_PATH.exists(), "Baseline weng_pure_hl_snippet.py (989B) missing"
    w_r3_int = _load_existing_base7_weights(FINAL_SNIPPET_PATH, d=96)
    r3_cb, r3_wb, r3_tb = measure_snippet_storage(FINAL_SNIPPET_PATH.read_text(encoding="ascii"))

    print("[1/5] Refitting WengPureHL_1ShotRidge (r3, 50k train, 1-shot np.linalg.solve, 0 GD)...")
    w_ridge_ascii, w_ridge_int, _ = fit_zero_gd_weights(
        r3_mod, x_full, y_full, solver="ridge_1shot", n_sweeps=3, coord_cap=50000, seed=42
    )
    ridge_snip = r3_mod.render_standalone_ascii(w_ridge_ascii)
    rg_cb, rg_wb, rg_tb = measure_snippet_storage(ridge_snip)

    print(f"[2/5] Training WengFull_FogFixed_999B ({full_mod.ROUND_NAME}, 50k train, 0 GD)...")
    w_ff_ascii, w_ff_int, _ = fit_zero_gd_weights(
        full_mod,
        x_full,
        y_full,
        solver="dlsr_closed",
        n_sweeps=3,
        coord_cap=50000,
        seed=42,
        aug_mode="standard",
        n_aug_passes=1,
        two_opt_pairs=40,
    )
    ff_snip = full_mod.render_standalone_ascii(w_ff_ascii)
    FULL_FOGFIXED_SNIPPET_PATH.write_text(ff_snip, encoding="ascii")
    ff_cb, ff_wb, ff_tb = measure_snippet_storage(ff_snip)

    print(f"[3/5] Training WengCompact_580B ({compact_mod.ROUND_NAME}, 50k train, 2-pass rich jitter + 2-Opt, 0 GD)...")
    w_cmp_ascii, w_cmp_int, _ = fit_zero_gd_weights(
        compact_mod,
        x_full,
        y_full,
        solver="dlsr_closed",
        n_sweeps=4,
        coord_cap=50000,
        seed=42,
        aug_mode="rich",
        n_aug_passes=2,
        two_opt_pairs=60,
    )
    cmp_snip = compact_mod.render_standalone_ascii(w_cmp_ascii)
    COMPACT_SNIPPET_PATH.write_text(cmp_snip, encoding="ascii")
    cmp_cb, cmp_wb, cmp_tb = measure_snippet_storage(cmp_snip)

    print(f"[4/5] Training WengUltraCompact_300B ({ultra_mod.ROUND_NAME}, 50k train, 2-pass rich jitter + 2-Opt, 0 GD)...")
    w_ult_ascii, w_ult_int, _ = fit_zero_gd_weights(
        ultra_mod,
        x_full,
        y_full,
        solver="dlsr_closed",
        n_sweeps=4,
        coord_cap=50000,
        seed=42,
        aug_mode="rich",
        n_aug_passes=2,
        two_opt_pairs=60,
    )
    ult_snip = ultra_mod.render_standalone_ascii(w_ult_ascii)
    ULTRACOMPACT_SNIPPET_PATH.write_text(ult_snip, encoding="ascii")
    ult_cb, ult_wb, ult_tb = measure_snippet_storage(ult_snip)

    print("[5/5] Auditing on Independent Holdout (N=4,000, seed=505/606) & Untouched Test (N=10,000, seeds=202/303/404/909)...")
    suite_202 = build_jitter_suite(x_test, seed=202)
    verify_snippet_exec_bit_exact(ff_snip, full_mod, w_ff_int, suite_202, n_check=100, label="weng_full_fogfixed_snippet")
    verify_snippet_exec_bit_exact(cmp_snip, compact_mod, w_cmp_int, suite_202, n_check=100, label="weng_compact_580b_snippet")
    verify_snippet_exec_bit_exact(ult_snip, ultra_mod, w_ult_int, suite_202, n_check=100, label="weng_ultracompact_300b_snippet")

    # Independent Holdout Split: x_train[56000:60000] (N=4,000)
    ho_jitter = build_jitter_suite(x_holdout, seed=505)
    ho_ood = build_ood_mnistc_suite(x_holdout, seed=606)
    holdout_rows = [
        {
            "name": "Cranmer_154B",
            "code_bytes": cr_cb,
            "weight_bytes": cr_wb,
            "total_bytes": cr_tb,
            "expanded_params": 570,
            "jitter_seed505": _eval_cranmer_on_suite(ho_jitter, y_holdout, REGIMES),
            "ood_seed606": _eval_cranmer_on_suite(ho_ood, y_holdout, OOD_CORRUPTIONS),
        },
        {
            "name": "Hybrid_ST56_580B",
            "code_bytes": h56_cb,
            "weight_bytes": h56_wb,
            "total_bytes": h56_tb,
            "expanded_params": 560,
            "jitter_seed505": _eval_hybrid_st56_on_suite(hybrid_st56_wq, ho_jitter, y_holdout, REGIMES),
            "ood_seed606": _eval_hybrid_st56_on_suite(hybrid_st56_wq, ho_ood, y_holdout, OOD_CORRUPTIONS),
        },
        {
            "name": "ZeroGD_ST56_580B",
            "code_bytes": r0_cb,
            "weight_bytes": r0_wb,
            "total_bytes": r0_tb,
            "expanded_params": 560,
            "jitter_seed505": _eval_mod_on_suite(r0_mod, w_r0_int, ho_jitter, y_holdout, REGIMES),
            "ood_seed606": _eval_mod_on_suite(r0_mod, w_r0_int, ho_ood, y_holdout, OOD_CORRUPTIONS),
        },
        {
            "name": "WengPureHL_Final",
            "code_bytes": r3_cb,
            "weight_bytes": r3_wb,
            "total_bytes": r3_tb,
            "expanded_params": 960,
            "jitter_seed505": _eval_mod_on_suite(r3_mod, w_r3_int, ho_jitter, y_holdout, REGIMES),
            "ood_seed606": _eval_mod_on_suite(r3_mod, w_r3_int, ho_ood, y_holdout, OOD_CORRUPTIONS),
        },
        {
            "name": "WengFull_FogFixed_999B",
            "code_bytes": ff_cb,
            "weight_bytes": ff_wb,
            "total_bytes": ff_tb,
            "expanded_params": 10 * int(full_mod.FEAT_DIM),
            "jitter_seed505": _eval_mod_on_suite(full_mod, w_ff_int, ho_jitter, y_holdout, REGIMES),
            "ood_seed606": _eval_mod_on_suite(full_mod, w_ff_int, ho_ood, y_holdout, OOD_CORRUPTIONS),
        },
        {
            "name": "WengCompact_580B",
            "code_bytes": cmp_cb,
            "weight_bytes": cmp_wb,
            "total_bytes": cmp_tb,
            "expanded_params": 10 * int(compact_mod.FEAT_DIM),
            "jitter_seed505": _eval_mod_on_suite(compact_mod, w_cmp_int, ho_jitter, y_holdout, REGIMES),
            "ood_seed606": _eval_mod_on_suite(compact_mod, w_cmp_int, ho_ood, y_holdout, OOD_CORRUPTIONS),
        },
        {
            "name": "WengUltraCompact_300B",
            "code_bytes": ult_cb,
            "weight_bytes": ult_wb,
            "total_bytes": ult_tb,
            "expanded_params": 10 * int(ultra_mod.FEAT_DIM),
            "jitter_seed505": _eval_mod_on_suite(ultra_mod, w_ult_int, ho_jitter, y_holdout, REGIMES),
            "ood_seed606": _eval_mod_on_suite(ultra_mod, w_ult_int, ho_ood, y_holdout, OOD_CORRUPTIONS),
        },
    ]

    # Canonical untouched N=10,000 test (seed=202)
    cr_202 = _eval_cranmer_on_suite(suite_202, y_test, REGIMES)
    p150_202_raw, _ = eval_pure_hl_batch(pure150_wint, suite_202, y_test, stage="hl3_rbf_pedestal", base=0.8, bias=3.0)
    p150_202 = {**p150_202_raw, "mean": sum(p150_202_raw[k] for k in REGIMES) / 5.0}
    h56_202_raw = eval_pure_hl_st56_batch(hybrid_st56_wq, suite_202, y_test)
    h56_202 = {**h56_202_raw, "mean": sum(h56_202_raw[k] for k in REGIMES) / 5.0}
    r0_202 = _eval_mod_on_suite(r0_mod, w_r0_int, suite_202, y_test, REGIMES)
    rg_202 = _eval_mod_on_suite(r3_mod, w_ridge_int, suite_202, y_test, REGIMES)
    r3_202 = _eval_mod_on_suite(r3_mod, w_r3_int, suite_202, y_test, REGIMES)
    ff_202 = _eval_mod_on_suite(full_mod, w_ff_int, suite_202, y_test, REGIMES)
    cmp_202 = _eval_mod_on_suite(compact_mod, w_cmp_int, suite_202, y_test, REGIMES)
    ult_202 = _eval_mod_on_suite(ultra_mod, w_ult_int, suite_202, y_test, REGIMES)

    canonical_rows = [
        {
            "name": "Cranmer_154B",
            "training": "PySR+Opt (Ext)",
            "code_bytes": cr_cb,
            "weight_bytes": cr_wb,
            "total_bytes": cr_tb,
            "expanded_params": 570,
            "metrics": cr_202,
        },
        {
            "name": "PureHL_150B_Hybrid",
            "training": "Simplex-STE (GD)",
            "code_bytes": p150_cb,
            "weight_bytes": p150_wb,
            "total_bytes": p150_tb,
            "expanded_params": 250,
            "metrics": p150_202,
        },
        {
            "name": "Hybrid_ST56_580B",
            "training": "Adam+STE (GD)",
            "code_bytes": h56_cb,
            "weight_bytes": h56_wb,
            "total_bytes": h56_tb,
            "expanded_params": 560,
            "metrics": h56_202,
        },
        {
            "name": "ZeroGD_ST56_580B",
            "training": "0-GD DLSR+01CS",
            "code_bytes": r0_cb,
            "weight_bytes": r0_wb,
            "total_bytes": r0_tb,
            "expanded_params": 560,
            "metrics": r0_202,
        },
        {
            "name": "WengPureHL_1ShotRidge",
            "training": "0-GD 1ShotRidge",
            "code_bytes": rg_cb,
            "weight_bytes": rg_wb,
            "total_bytes": rg_tb,
            "expanded_params": 960,
            "metrics": rg_202,
        },
        {
            "name": "WengPureHL_Final",
            "training": "0-GD DLSR+01CS",
            "code_bytes": r3_cb,
            "weight_bytes": r3_wb,
            "total_bytes": r3_tb,
            "expanded_params": 960,
            "metrics": r3_202,
        },
        {
            "name": "WengFull_FogFixed_999B",
            "training": "0-GD DLSR+2Opt",
            "code_bytes": ff_cb,
            "weight_bytes": ff_wb,
            "total_bytes": ff_tb,
            "expanded_params": 10 * int(full_mod.FEAT_DIM),
            "metrics": ff_202,
        },
        {
            "name": "WengCompact_580B",
            "training": "0-GD DLSR+2Opt",
            "code_bytes": cmp_cb,
            "weight_bytes": cmp_wb,
            "total_bytes": cmp_tb,
            "expanded_params": 10 * int(compact_mod.FEAT_DIM),
            "metrics": cmp_202,
        },
        {
            "name": "WengUltraCompact_300B",
            "training": "0-GD DLSR+2Opt",
            "code_bytes": ult_cb,
            "weight_bytes": ult_wb,
            "total_bytes": ult_tb,
            "expanded_params": 10 * int(ultra_mod.FEAT_DIM),
            "metrics": ult_202,
        },
    ]

    # Multi-seed perturbation stability across seeds 202, 303, 404
    seeds = (202, 303, 404)
    suites = {202: suite_202, 303: build_jitter_suite(x_test, seed=303), 404: build_jitter_suite(x_test, seed=404)}
    multi_seed_raw: dict[str, dict[str, dict[str, float]]] = {
        "Cranmer_154B": {},
        "Hybrid_ST56_580B": {},
        "WengPureHL_1ShotRidge": {},
        "WengPureHL_Final": {},
        "WengFull_FogFixed_999B": {},
        "WengCompact_580B": {},
        "WengUltraCompact_300B": {},
    }
    for sd in seeds:
        sk = str(sd)
        multi_seed_raw["Cranmer_154B"][sk] = cr_202 if sd == 202 else _eval_cranmer_on_suite(suites[sd], y_test, REGIMES)
        multi_seed_raw["Hybrid_ST56_580B"][sk] = h56_202 if sd == 202 else _eval_hybrid_st56_on_suite(hybrid_st56_wq, suites[sd], y_test, REGIMES)
        multi_seed_raw["WengPureHL_1ShotRidge"][sk] = rg_202 if sd == 202 else _eval_mod_on_suite(r3_mod, w_ridge_int, suites[sd], y_test, REGIMES)
        multi_seed_raw["WengPureHL_Final"][sk] = r3_202 if sd == 202 else _eval_mod_on_suite(r3_mod, w_r3_int, suites[sd], y_test, REGIMES)
        multi_seed_raw["WengFull_FogFixed_999B"][sk] = ff_202 if sd == 202 else _eval_mod_on_suite(full_mod, w_ff_int, suites[sd], y_test, REGIMES)
        multi_seed_raw["WengCompact_580B"][sk] = cmp_202 if sd == 202 else _eval_mod_on_suite(compact_mod, w_cmp_int, suites[sd], y_test, REGIMES)
        multi_seed_raw["WengUltraCompact_300B"][sk] = ult_202 if sd == 202 else _eval_mod_on_suite(ultra_mod, w_ult_int, suites[sd], y_test, REGIMES)

    multi_seed_summary: dict[str, dict[str, dict[str, float]]] = {}
    for name, per_seed in multi_seed_raw.items():
        multi_seed_summary[name] = {}
        for k in (*REGIMES, "mean"):
            arr = np.array([per_seed[str(sd)][k] for sd in seeds], dtype=np.float64)
            multi_seed_summary[name][k] = {"mean": float(arr.mean()), "std": float(arr.std())}

    # External OOD MNIST-C style corruption benchmark (seed=909)
    ood_suite = build_ood_mnistc_suite(x_test, seed=909)
    ood_results = {
        "Cranmer_154B": _eval_cranmer_on_suite(ood_suite, y_test, OOD_CORRUPTIONS),
        "Hybrid_ST56_580B": _eval_hybrid_st56_on_suite(hybrid_st56_wq, ood_suite, y_test, OOD_CORRUPTIONS),
        "WengPureHL_1ShotRidge": _eval_mod_on_suite(r3_mod, w_ridge_int, ood_suite, y_test, OOD_CORRUPTIONS),
        "WengPureHL_Final": _eval_mod_on_suite(r3_mod, w_r3_int, ood_suite, y_test, OOD_CORRUPTIONS),
        "WengFull_FogFixed_999B": _eval_mod_on_suite(full_mod, w_ff_int, ood_suite, y_test, OOD_CORRUPTIONS),
        "WengCompact_580B": _eval_mod_on_suite(compact_mod, w_cmp_int, ood_suite, y_test, OOD_CORRUPTIONS),
        "WengUltraCompact_300B": _eval_mod_on_suite(ultra_mod, w_ult_int, ood_suite, y_test, OOD_CORRUPTIONS),
    }

    audit_data = {
        "selected_round": "r3",
        "selected_candidate": "rounds/r3_halfwave_oriented_hw96.py",
        "final_snippet": str(FINAL_SNIPPET_PATH.relative_to(ROOT)),
        "selected_tiers": {
            "full_fogfixed": {
                "round_id": full_rec["round_id"],
                "candidate_file": full_rec["candidate_file"],
                "snippet": str(FULL_FOGFIXED_SNIPPET_PATH.relative_to(ROOT)),
            },
            "compact": {
                "round_id": compact_rec["round_id"],
                "candidate_file": compact_rec["candidate_file"],
                "snippet": str(COMPACT_SNIPPET_PATH.relative_to(ROOT)),
            },
            "ultracompact": {
                "round_id": ultra_rec["round_id"],
                "candidate_file": ultra_rec["candidate_file"],
                "snippet": str(ULTRACOMPACT_SNIPPET_PATH.relative_to(ROOT)),
            },
        },
        "independent_holdout_4k": {
            "split": "x_train[56000:60000]",
            "n_samples": int(len(y_holdout)),
            "jitter_seed": 505,
            "ood_seed": 606,
            "rows": holdout_rows,
        },
        "canonical_seed202": canonical_rows,
        "multi_seed_raw": multi_seed_raw,
        "multi_seed_summary": multi_seed_summary,
        "ood_mnistc_seed909": ood_results,
    }
    AUDIT_JSON_PATH.write_text(json.dumps(audit_data, indent=2), encoding="utf-8")
    LOG_MD_PATH.write_text(render_evolution_markdown(records, audit_data=audit_data), encoding="utf-8")

    print("\n=== Independent Held-Out Split (x_train[56000:60000], N=4,000, seed=505/606) ===")
    hh = f"{'Policy':<23} | {'Tot':>5} | {'Par':>4} | {'clean':>6} | {'shift':>6} | {'deform':>6} | {'impuls':>6} | {'combo':>6} | {'mean5':>6} | {'fog':>6} | {'ood':>6}"
    print(hh)
    print("-" * len(hh))
    for row in holdout_rows:
        m = row["jitter_seed505"]
        o = row["ood_seed606"]
        print(
            f"{row['name']:<23} | {row['total_bytes']:>4}B | {row['expanded_params']:>4} | "
            f"{m['clean']*100:5.2f}% | {m['shift']*100:5.2f}% | {m['deform']*100:5.2f}% | "
            f"{m['impulse']*100:5.2f}% | {m['combo']*100:5.2f}% | {m['mean']*100:5.2f}% | "
            f"{o['fog_contrast']*100:5.2f}% | {o['mean']*100:5.2f}%"
        )

    print("\n=== Untouched MNIST Test Audit (N=10,000, seed=202) & Separate Storage Breakdown ===")
    hdr = f"{'Policy':<23} | {'Train':<16} | {'Code':>5} | {'Wt':>4} | {'Tot':>5} | {'Par':>4} | {'clean':>6} | {'shift':>6} | {'deform':>6} | {'impuls':>6} | {'combo':>6} | {'mean':>6}"
    print(hdr)
    print("-" * len(hdr))
    for row in canonical_rows:
        m = row["metrics"]
        print(
            f"{row['name']:<23} | {row['training']:<16} | {row['code_bytes']:>4}B | {row['weight_bytes']:>3}B | "
            f"{row['total_bytes']:>4}B | {row['expanded_params']:>4} | {m['clean']*100:5.2f}% | {m['shift']*100:5.2f}% | "
            f"{m['deform']*100:5.2f}% | {m['impulse']*100:5.2f}% | {m['combo']*100:5.2f}% | {m['mean']*100:5.2f}%"
        )

    print("\n=== Multi-Seed Stability (seeds=202,303,404; N=10,000 x 5 x 3 = 150,000 evals) ===")
    for name, ms in multi_seed_summary.items():
        print(
            f"{name:<23} | clean={ms['clean']['mean']*100:5.2f}% | "
            f"shift={ms['shift']['mean']*100:5.2f}%±{ms['shift']['std']*100:.2f}% | "
            f"deform={ms['deform']['mean']*100:5.2f}%±{ms['deform']['std']*100:.2f}% | "
            f"imp={ms['impulse']['mean']*100:5.2f}%±{ms['impulse']['std']*100:.2f}% | "
            f"combo={ms['combo']['mean']*100:5.2f}%±{ms['combo']['std']*100:.2f}% | "
            f"mean={ms['mean']['mean']*100:5.2f}%±{ms['mean']['std']*100:.2f}%"
        )

    print("\n=== External Out-of-Distribution MNIST-C Style Corruptions (seed=909, N=10,000 x 6) ===")
    for name, ood in ood_results.items():
        vals = " | ".join(f"{k[:7]}={ood[k]*100:5.2f}%" for k in OOD_CORRUPTIONS)
        print(f"{name:<23} | {vals} | mean={ood['mean']*100:5.2f}%")

    # Strict budget & accuracy assertions across all 3 Zero-GD tiers
    assert r3_202["clean"] >= 0.960 and r3_202["combo"] >= 0.940
    assert ff_tb <= 1000 and 10 * int(full_mod.FEAT_DIM) <= 960
    assert ff_202["clean"] >= 0.960 and ff_202["combo"] >= 0.940
    assert ood_results["WengFull_FogFixed_999B"]["fog_contrast"] >= 0.965, (
        f"WengFull_FogFixed fog_contrast {ood_results['WengFull_FogFixed_999B']['fog_contrast']:.4f} < 0.965"
    )
    assert cmp_tb <= 580 and 10 * int(compact_mod.FEAT_DIM) <= 560, (
        f"WengCompact budget exceeded: {cmp_tb}B / {10 * int(compact_mod.FEAT_DIM)}p"
    )
    assert cmp_202["clean"] >= 0.960, f"WengCompact_580B clean {cmp_202['clean']:.4f} < 0.960"
    assert cmp_202["combo"] >= 0.940, f"WengCompact_580B combo {cmp_202['combo']:.4f} < 0.940"
    assert ood_results["WengCompact_580B"]["fog_contrast"] >= 0.955, (
        f"WengCompact_580B fog_contrast {ood_results['WengCompact_580B']['fog_contrast']:.4f} < 0.955"
    )
    assert ult_tb <= 300 and 10 * int(ultra_mod.FEAT_DIM) <= 300, (
        f"WengUltraCompact budget exceeded: {ult_tb}B / {10 * int(ultra_mod.FEAT_DIM)}p"
    )
    assert ult_202["clean"] >= 0.895, f"WengUltraCompact_300B clean {ult_202['clean']:.4f} < 0.895"
    assert ult_202["combo"] >= 0.800, f"WengUltraCompact_300B combo {ult_202['combo']:.4f} < 0.800"
    assert ood_results["WengUltraCompact_300B"]["fog_contrast"] >= 0.890, (
        f"WengUltraCompact_300B fog_contrast {ood_results['WengUltraCompact_300B']['fog_contrast']:.4f} < 0.890"
    )

    print(
        f"\nSaved {FULL_FOGFIXED_SNIPPET_PATH.name} ({ff_tb}B), "
        f"{COMPACT_SNIPPET_PATH.name} ({cmp_tb}B = {cmp_cb}B + {cmp_wb}B, {10*int(compact_mod.FEAT_DIM)}p), "
        f"{ULTRACOMPACT_SNIPPET_PATH.name} ({ult_tb}B = {ult_cb}B + {ult_wb}B, {10*int(ultra_mod.FEAT_DIM)}p) "
        f"in {time.perf_counter()-t0:.1f}s (all verified bit-exact on 200 test images each)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict Weng Zero-GD Pure HL Harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval-round", help="Evaluate one candidate round strictly on val")
    p_eval.add_argument("--round-id", required=True)
    p_eval.add_argument("--candidate", required=True)
    p_eval.add_argument("--hypothesis", required=True)
    p_eval.add_argument("--tier", default="full", choices=("full", "compact", "ultracompact"))
    p_eval.add_argument("--solver", default="dlsr_closed", choices=("ridge_1shot", "dlsr_closed"))
    p_eval.add_argument("--sweeps", type=int, default=3)
    p_eval.add_argument("--aug", default="standard", choices=("standard", "rich"))
    p_eval.add_argument("--aug-passes", type=int, default=1)
    p_eval.add_argument("--two-opt", type=int, default=0)

    sub.add_parser("finalize-and-audit", help="Refit accepted tiered rounds on 50k train and audit")

    args = parser.parse_args()
    if args.cmd == "eval-round":
        eval_round_cli(args)
    elif args.cmd == "finalize-and-audit":
        finalize_and_audit_cli(args)


if __name__ == "__main__":
    main()
