"""Closed-loop Heuristic Learning synthesizer for pixel-jitter-robust MNIST Code-as-Policy."""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from bench import (
    REGIMES,
    apply_train_jitter,
    build_jitter_suite,
    diagnose_and_gate,
    load_mnist,
)

OUT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class PolicySpec:
    """Declarative code-block specification rendered into standalone pure-NumPy source."""

    name: str
    denoise_median: bool = False
    moment_align: bool = False
    multiscale_hog: bool = False
    rff_dim: int = 0
    ridge_lam: float = 10.0
    jitter_gram: bool = False


def render_policy_source(spec: PolicySpec) -> str:
    """Synthesize minimal standalone pure-NumPy Code-as-Policy Python source."""
    lines = [
        f'"""Auto-synthesized pure-NumPy MNIST policy ({spec.name}). Zero NN, zero backprop."""',
        "",
        "import numpy as np",
    ]
    if spec.denoise_median:
        lines.append("from numpy.lib.stride_tricks import sliding_window_view")
    lines.append("")

    if spec.moment_align:
        lines.extend([
            "def _bilinear(c: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:",
            "    x0 = np.floor(gx).astype(np.int32)",
            "    y0 = np.floor(gy).astype(np.int32)",
            "    wx, wy = gx - x0, gy - y0",
            "    x0c, x1c = np.clip(x0, 0, 27), np.clip(x0 + 1, 0, 27)",
            "    y0c, y1c = np.clip(y0, 0, 27), np.clip(y0 + 1, 0, 27)",
            "    valid = ((gx >= -0.5) & (gx <= 27.5) & (gy >= -0.5) & (gy <= 27.5)).astype(np.float32)",
            "    idx = np.arange(len(c))[:, None, None]",
            "    return (((1.0 - wy) * (1.0 - wx) * c[idx, y0c, x0c]",
            "             + (1.0 - wy) * wx * c[idx, y0c, x1c]",
            "             + wy * (1.0 - wx) * c[idx, y1c, x0c]",
            "             + wy * wx * c[idx, y1c, x1c]) * valid)",
            "",
        ])

    lines.append("def _chunk_features(c: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:")
    if spec.denoise_median:
        lines.extend([
            "    pad = np.pad(c, ((0, 0), (1, 1), (1, 1)), mode='constant')",
            "    win = sliding_window_view(pad, (3, 3), axis=(1, 2)).reshape(-1, 28, 28, 9)",
            "    rk = np.partition(win, (2, 6), axis=-1)",
            "    c = np.clip(c, rk[..., 2], rk[..., 6])",
        ])
    if spec.moment_align:
        lines.extend([
            "    fg = np.where(c > 0.25, c, 0.0)",
            "    raw_mass = fg.sum(axis=(1, 2), keepdims=True)",
            "    ok = raw_mass > 1.0",
            "    mass = np.where(ok, raw_mass, 1.0)",
            "    yy, xx = np.mgrid[0:28, 0:28].astype(np.float32)",
            "    cx = np.where(ok, (fg * xx).sum(axis=(1, 2), keepdims=True) / mass, 13.5)",
            "    cy = np.where(ok, (fg * yy).sum(axis=(1, 2), keepdims=True) / mass, 13.5)",
            "    dx, dy = xx[None] - cx, yy[None] - cy",
            "    uyy = np.where(ok, (fg * dy * dy).sum(axis=(1, 2), keepdims=True) / mass, 32.49) + 1e-4",
            "    uxy = np.where(ok, (fg * dx * dy).sum(axis=(1, 2), keepdims=True) / mass, 0.0)",
            "    shear = np.clip(uxy / uyy, -0.65, 0.65)",
            "    scale = np.clip(np.sqrt(uyy) / 5.7, 0.65, 1.45)",
            "    u, v = (xx[None] - 13.5) * scale, (yy[None] - 13.5) * scale",
            "    c = _bilinear(c, cx + u + shear * v, cy + v)",
            "    c = c / (c.max(axis=(1, 2), keepdims=True) + 1e-5)",
        ])
    if spec.multiscale_hog:
        lines.extend([
            "    p = np.pad(c, ((0, 0), (1, 1), (1, 1)), mode='constant')",
            "    s = (p[:, :-2, :] + 2.0 * p[:, 1:-1, :] + p[:, 2:, :]) * 0.25",
            "    s = (s[:, :, :-2] + 2.0 * s[:, :, 1:-1] + s[:, :, 2:]) * 0.25",
            "    ps = np.pad(s, ((0, 0), (1, 1), (1, 1)), mode='constant')",
            "    gx = ps[:, 1:-1, 2:] - ps[:, 1:-1, :-2]",
            "    gy = ps[:, 2:, 1:-1] - ps[:, :-2, 1:-1]",
            "    ths = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False, dtype=np.float32)",
            "    dirs = np.maximum(0.0, gx[..., None] * np.cos(ths) + gy[..., None] * np.sin(ths))",
            "    feats = []",
            "    for g in (2, 4, 7):",
            "        bs = 28 // g",
            "        b = dirs.reshape(len(c), g, bs, g, bs, 8).mean(axis=(2, 4)).reshape(len(c), -1)",
            "        feats.append(b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-4))",
            "    low = s.reshape(len(c), 7, 4, 7, 4).mean(axis=(2, 4)).reshape(len(c), -1)",
            "    feats.append(low / (np.linalg.norm(low, axis=1, keepdims=True) + 1e-4))",
            "    h = np.concatenate(feats, axis=1)",
        ])
    else:
        lines.append("    h = c.reshape(len(c), -1)")

    if spec.rff_dim > 0:
        lines.extend([
            "    z = np.maximum(0.0, h @ params['proj'] + params['bias'])",
            f"    return np.concatenate([h, z / np.sqrt({float(spec.rff_dim)})], axis=1)",
        ])
    else:
        lines.append("    return h")

    lines.extend([
        "",
        "def extract_features(imgs: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:",
        "    return np.concatenate([_chunk_features(imgs[i : i + 4096], params) for i in range(0, len(imgs), 4096)], axis=0)",
        "",
        "def predict(imgs: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:",
        "    preds = [(_chunk_features(imgs[i : i + 4096], params) @ params['W'] + params['b']).argmax(axis=1) for i in range(0, len(imgs), 4096)]",
        "    return np.concatenate(preds, axis=0)",
        "",
        'if __name__ == "__main__":',
        '    script_path = __file__.replace("\\\\", "/")',
        '    base = script_path.rsplit("/", 1)[0]',
        '    params = dict(np.load(base + "/evolved_weights.npz"))',
        "    try:",
        '        data = np.load(base + "/mnist.npz")',
        "    except OSError:",
        '        data = np.load("/".join(script_path.split("/")[:3]) + "/.keras/datasets/mnist.npz")',
        '    x_te = data["x_test"].astype(np.float32) / 255.0',
        '    y_te = data["y_test"].astype(np.int64)',
        "    acc = float((predict(x_te, params) == y_te).mean())",
        '    print(f"Standalone evolved_policy.py clean MNIST test acc (N={len(y_te)}): {acc * 100:.2f}%")',
        "",
    ])
    return "\n".join(lines)


def assert_pure_numpy_ast(source: str) -> None:
    """Verify synthesized code parses cleanly and imports strictly numpy (zero NN libs)."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name == "numpy", f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod == "numpy" or mod.startswith("numpy."), f"Forbidden import from: {mod}"


def compile_and_fit(
    source: str,
    spec: PolicySpec,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int = 42,
) -> tuple[Callable[[np.ndarray, dict[str, np.ndarray]], np.ndarray], dict[str, np.ndarray]]:
    """AST-verify, exec synthesized policy code, and solve closed-form streaming Ridge."""
    assert_pure_numpy_ast(source)
    ns: dict[str, object] = {}
    exec(source, ns)  # noqa: S102
    chunk_fn = ns["_chunk_features"]
    predict_fn = ns["predict"]
    assert callable(chunk_fn) and callable(predict_fn)

    params: dict[str, np.ndarray] = {}
    if spec.rff_dim > 0:
        in_dim = 601 if spec.multiscale_hog else 784
        rng = np.random.default_rng(seed)
        params["proj"] = rng.normal(0.0, 1.8, (in_dim, spec.rff_dim)).astype(np.float32)
        params["bias"] = rng.uniform(-0.2, 0.2, (1, spec.rff_dim)).astype(np.float32)

    eye10 = np.eye(10, dtype=np.float32)
    passes = [x_tr, apply_train_jitter(x_tr, seed=seed + 1)] if spec.jitter_gram else [x_tr]
    gram: np.ndarray | None = None
    rhs: np.ndarray | None = None

    for arr in passes:
        for i in range(0, len(arr), 4096):
            f_c = chunk_fn(arr[i : i + 4096], params)
            ones = np.ones((len(f_c), 1), dtype=np.float32)
            fb = np.concatenate([f_c, ones], axis=1)
            y_c = eye10[y_tr[i : i + 4096]]
            if gram is None or rhs is None:
                d = fb.shape[1]
                gram = np.zeros((d, d), dtype=np.float32)
                rhs = np.zeros((d, 10), dtype=np.float32)
            gram += fb.T @ fb
            rhs += fb.T @ y_c

    assert gram is not None and rhs is not None
    gram64 = gram.astype(np.float64)
    rhs64 = rhs.astype(np.float64)
    reg = np.full(gram64.shape[0], spec.ridge_lam, dtype=np.float64)
    reg[-1] = 1e-4
    gram64[np.diag_indices_from(gram64)] += reg
    w_full = np.linalg.solve(gram64, rhs64).astype(np.float32)
    params["W"], params["b"] = w_full[:-1], w_full[-1:]
    return predict_fn, params


def evaluate_suite(
    predict_fn: Callable[[np.ndarray, dict[str, np.ndarray]], np.ndarray],
    params: dict[str, np.ndarray],
    suite: dict[str, np.ndarray],
    y_true: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    """Evaluate policy accuracy across all 5 pixel-jitter regimes."""
    metrics: dict[str, float] = {}
    combo_pred = np.empty_like(y_true)
    for k in REGIMES:
        pred = predict_fn(suite[k], params)
        metrics[k] = float((pred == y_true).mean())
        if k == "combo":
            combo_pred = pred
    return metrics, combo_pred


def propose_code_patch(spec: PolicySpec, diagnosis: str) -> PolicySpec | None:
    """Failure-driven code-operator mutator (swap hook for a coding-agent LLM if desired)."""
    if diagnosis == "SHIFT_SENSITIVE" and not spec.moment_align:
        return replace(spec, name="v1_moment_align", moment_align=True)
    if diagnosis == "IMPULSE_SENSITIVE" and not spec.denoise_median:
        return replace(spec, name="v2_denoise_align", denoise_median=True)
    if diagnosis == "DEFORM_SENSITIVE" and not spec.multiscale_hog:
        return replace(spec, name="v3_multiscale_hog", multiscale_hog=True, ridge_lam=1.0)
    if diagnosis == "CAPACITY_BOTTLENECK" and spec.rff_dim == 0:
        return replace(
            spec,
            name="v4_rff_jitter_ridge",
            rff_dim=2048,
            ridge_lam=0.5,
            jitter_gram=True,
        )
    return None


def fmt_row(label: str, metrics: dict[str, float], extra: str = "") -> str:
    vals = " | ".join(f"{metrics[k] * 100:5.2f}%" for k in REGIMES)
    mean = sum(metrics.values()) / len(metrics) * 100.0
    return f"{label:<22} | {vals} | {mean:5.2f}% | {extra}"


def run_hl_loop() -> None:
    """Execute closed-loop HL search on val, export evolved_policy.py, verify on 10k test."""
    t0 = time.perf_counter()
    (x_s_tr, y_s_tr), (x_val, y_val), (x_full, y_full), (x_te, y_te) = load_mnist()
    val_suite = build_jitter_suite(x_val, seed=101)
    test_suite = build_jitter_suite(x_te, seed=202)

    header = (
        f"{'Policy / Round':<22} | {'clean':>6} | {'shift':>6} | {'deform':>6} | "
        f"{'impuls':>6} | {'combo':>6} | {'mean':>6} | Diagnosis / Gate"
    )
    print("\n=== Closed-Loop Heuristic Learning (Search Split: 15k train / 2k val) ===")
    print(header)
    print("-" * len(header))

    spec = PolicySpec(name="v0_raw_ridge")
    best_spec, best_source, best_metrics = spec, "", None
    tried: set[PolicySpec] = set()

    for step in range(6):
        tried.add(spec)
        source = render_policy_source(spec)
        pred_fn, params = compile_and_fit(source, spec, x_s_tr, y_s_tr)
        metrics, combo_pred = evaluate_suite(pred_fn, params, val_suite, y_val)
        passed, diag, confs = diagnose_and_gate(metrics, best_metrics, y_val, combo_pred)
        conf_str = ",".join(f"{a}->{b}:{c}" for a, b, c in confs[:2])
        gate_str = f"{'PASS' if passed else 'REVERT'} -> {diag} ({conf_str})"
        print(fmt_row(f"R{step}:{spec.name}", metrics, gate_str))

        if passed:
            best_spec, best_source, best_metrics = spec, source, metrics
        else:
            spec = best_spec

        nxt = propose_code_patch(best_spec, diag)
        if nxt is None or nxt in tried:
            break
        spec = nxt

    policy_path = OUT_DIR / "evolved_policy.py"
    weights_path = OUT_DIR / "evolved_weights.npz"
    policy_path.write_text(best_source, encoding="utf-8")

    print("\n=== Final Untouched MNIST Test Evaluation (50k train -> 10k x 5 regimes) ===")
    print(header)
    print("-" * len(header))
    for cand in (PolicySpec(name="v0_raw_ridge"), best_spec):
        src = render_policy_source(cand)
        pred_fn, params = compile_and_fit(src, cand, x_full, y_full)
        t_metrics, t_combo = evaluate_suite(pred_fn, params, test_suite, y_te)
        _, _, t_confs = diagnose_and_gate(t_metrics, None, y_te, t_combo)
        extra = "top_err=" + ",".join(f"{a}->{b}:{c}" for a, b, c in t_confs)
        print(fmt_row(cand.name, t_metrics, extra))
        if cand == best_spec:
            np.savez(weights_path, **params)

    loc = len(best_source.splitlines())
    print(
        f"\nExported {policy_path} ({loc} LOC, pure NumPy) & {weights_path.name} "
        f"in {time.perf_counter() - t0:.2f}s."
    )


if __name__ == "__main__":
    run_hl_loop()
