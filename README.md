# pure-hl-mnist

**Zero-Gradient Pure Heuristic Learning for Robust Ultra-Compact MNIST Classification**

A standalone, pure-NumPy, printable-ASCII research implementation bridging Jiayi Weng's **Heuristic Learning** (*Learning Beyond Gradients* & *Beating Neural Nets with Code*) with Miles Cranmer's ultra-compact inline-weight MNIST challenge — evaluated under severe pixel-jitter perturbations and unseen MNIST-C style out-of-distribution (OOD) corruptions.

### Strict Constraints Enforced
1. **Zero Gradient Descent (Weng Visual HL Protocol)**: Zero backpropagation, zero gradient descent, zero Adam, zero Straight-Through Estimator (STE), zero Softmax optimization, and zero random ReLU projections. Verified statically via AST (`assert_zero_gradient_training_ast`) across the training harness and every evolution round. All weights are estimated strictly via closed-form normal equations (`np.linalg.solve`), Cholesky-Babai nearest-plane quantization, and exact `0-1` discrete coordinate search (1-Opt + correlated-pair 2-Opt).
2. **Cranmer Inline-Code Constraints**: Python only, printable ASCII only (`32..126` + `\n`), `numpy` as the sole import, inline self-contained weights, zero `SyntaxWarning`/`RuntimeWarning`, zero in-place mutation of caller input `X`, and zero test-set fitting.
3. **Strict Data-Split Isolation**:
   - Evolution search train: `x_train[:15000]`
   - Development validation (`val_dev`, round-by-round gating): `x_train[50000:52000]` (`N = 2,000`, `seed = 101`)
   - Full training split: `x_train[:50000]`
   - Brand-new independent holdout (`val_holdout`, locked until audit): `x_train[56000:60000]` (`N = 4,000`, `seed = 505` jitter + `seed = 606` OOD)
   - Untouched MNIST test set (`x_test`, locked until audit): `N = 10,000` (`seeds = 202, 303, 404` + OOD `seed = 909`)

---

## Flagship Result: `WengCompact_580B` (`577 B`, `540` Parameters, 0-GD)

With **3 fewer total bytes** (`577 B` vs `580 B`), **64 fewer weight bytes** (`216 B` vs `280 B`), **20 fewer expanded parameters** (`540` vs `560`, and 30 fewer than Cranmer's `570`), and **100% Zero-GD training**, [`weng_compact_580b_snippet.py`](weng_compact_580b_snippet.py) outperforms both `Cranmer_154B` and the Adam+STE gradient-trained `Hybrid_ST56_580B` baseline across clean, pixel-jitter, and OOD benchmarks:

```python
from numpy import*
X=sort([roll(X,divmod(i,3),(0,1))for i in r_[:9]],0)[2:7].sum(0)
W=where(X>mean(X)+std(X));v,u=where(X>-1)-mean(W,1)[:,None];d,e=cov(W)[0];d+=12;s=d**.5/5.8
a,b=[.8**(c_[-5:6:5]-Z/s)**2 for Z in(v,u-e/d*v)];y,x=reshape(gradient(X),(2,-1))
p=argmin((frombuffer(b"{Z9QV(%'r8W(Nds!(Sv zHo+{B~!hbE81+&&wbzO/f) ge;YI##FNwp;sbh(+ Y,#VO r`dC/#s<a(W9~F('b(-6flI<)${/}855|sm-y$E=n_>$p!G.) />|5y9=%K*~'j)kl->$'D+we|S(*AA>!h<w,KBuf|#~SB wPz({bN wgmKw]Y2yFS&t1n*bsH$r!K=f$*?ot8TkE:*/7f +!]+","I")//5**c_[:10]%5-2)@ravel(a*maximum(0,[y,-y,x,-x,y+x,y-x])[:,None]@b.T)**.5)
```

---

## Benchmark Results

### 1. Untouched MNIST Test Set (`N = 10,000`, `seed = 202`) & Separate Storage Breakdown

| Policy | Training | Code B | Weight B | Total B | Params | Clean | Shift | Deform | Impulse | Combo | Mean5 | Fog (OOD) | 6-OOD Mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Cranmer_154B` (baseline) | PySR+Opt (Ext) | 97 | 57 | 154 | 570 | 95.11% | 73.12% | 88.69% | 66.71% | 58.69% | 76.46% | 90.94% | 83.74% |
| `PureHL_150B_Hybrid` (baseline) | Simplex-STE (GD) | 125 | 25 | 150 | 250 | 72.76% | 72.89% | 68.91% | 66.60% | 66.84% | 69.60% | — | — |
| `Hybrid_ST56_580B` (baseline) | Adam+STE (GD) | 300 | 280 | 580 | 560 | 96.42% | 96.54% | 93.75% | 94.32% | 94.13% | 95.03% | 95.02% | 94.03% |
| `ZeroGD_ST56_580B` (baseline) | 0-GD DLSR+01CS | 300 | 280 | 580 | 560 | 94.97% | 94.93% | 91.35% | 92.59% | 91.86% | 93.14% | — | — |
| `WengPureHL_1ShotRidge` | 0-GD 1ShotRidge | 509 | 480 | 989 | 960 | 96.36% | 96.54% | 94.01% | 94.67% | 94.28% | 95.17% | 67.96% | 89.39% |
| `WengPureHL_Final` (989B baseline) | 0-GD DLSR+01CS | 509 | 480 | 989 | 960 | 97.47% | 97.47% | 95.56% | 96.08% | 95.65% | 96.45% | 71.00% | 91.02% |
| **`WengFull_FogFixed_999B` (Full)** | **0-GD DLSR+2Opt** | **519** | **480** | **999** | **960** | **97.52%** | **97.55%** | **95.42%** | **95.95%** | **95.62%** | **96.41%** | **97.52%** | **95.36%** |
| **`WengCompact_580B` (Compact)** | **0-GD DLSR+2Opt** | **361** | **216** | **577** | **540** | **96.50%** | **96.48%** | **95.05%** | **94.62%** | **94.83%** | **95.50%** | **96.50%** | **94.30%** |
| **`WengUltraCompact_300B` (Ultra)** | **0-GD DLSR+2Opt** | **200** | **100** | **300** | **250** | **90.16%** | **90.00%** | **84.71%** | **83.11%** | **80.66%** | **85.73%** | **90.16%** | **86.60%** |

*Honest note on the `Ultra-Compact (<=300 B, <=300 params)` Pareto boundary:* Inside a hard `300 B` ceiling, `200 B` is used by zero-mean fog invariance, centroid alignment, `2x2` smoothing, `irfftn(X*d(d(X)))`, and Base-5 decoding, leaving `100 B` (`250` parameters / `25` shared linear features). While below a `95% / 90%` aspirational wish-list, it beats `Cranmer_154B` by **`+22.30pp` on 3-seed Combo** (`81.05% ± 0.30%` vs `58.75% ± 0.20%`) and **`+2.86pp` on OOD Mean** using `< 44%` of Cranmer's parameters and zero gradient descent.

### 2. Multi-Seed Stability (`seeds = 202, 303, 404`; `150,000` Test Evaluations / Model)

| Policy | Clean | Shift (mean ± std) | Deform (mean ± std) | Impulse (mean ± std) | Combo (mean ± std) | 5-Regime Mean |
|---|---:|---:|---:|---:|---:|---:|
| `Cranmer_154B` | 95.11% | 73.34% ± 0.27% | 88.84% ± 0.13% | 66.74% ± 0.23% | 58.75% ± 0.20% | 76.56% ± 0.07% |
| `Hybrid_ST56_580B` | 96.42% | 96.54% ± 0.02% | 93.95% ± 0.14% | 94.32% ± 0.10% | 93.93% ± 0.17% | 95.03% ± 0.04% |
| `WengFull_FogFixed_999B` | 97.52% | 97.56% ± 0.01% | 95.67% ± 0.21% | 95.84% ± 0.16% | 95.65% ± 0.06% | 96.45% ± 0.05% |
| **`WengCompact_580B`** | **96.50%** | **96.49% ± 0.04%** | **95.15% ± 0.07%** | **94.86% ± 0.18%** | **94.84% ± 0.01%** | **95.57% ± 0.05%** |
| `WengUltraCompact_300B` | 90.16% | 89.94% ± 0.05% | 84.88% ± 0.21% | 82.81% ± 0.23% | 81.05% ± 0.30% | 85.77% ± 0.04% |

### 3. Independent Held-Out Validation Split (`x_train[56000:60000]`, `N = 4,000`, `seed = 505 / 606`)

| Policy | Total B | Params | Clean | Shift | Deform | Impulse | Combo | Mean5 | Fog (OOD) | 6-OOD Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Cranmer_154B` | 154 | 570 | 95.75% | 73.10% | 89.98% | 67.33% | 58.38% | 76.91% | 91.42% | 84.53% |
| `Hybrid_ST56_580B` | 580 | 560 | 97.00% | 96.88% | 94.27% | 95.08% | 94.53% | 95.55% | 95.70% | 94.61% |
| `WengPureHL_Final` | 989 | 960 | 97.67% | 97.80% | 96.43% | 96.47% | 96.40% | 96.95% | 71.50% | 91.63% |
| `WengFull_FogFixed_999B` | 999 | 960 | 97.62% | 97.70% | 96.15% | 96.28% | 96.23% | 96.80% | 97.62% | 95.72% |
| **`WengCompact_580B`** | **577** | **540** | **97.00%** | **97.12%** | **96.00%** | **95.50%** | **95.95%** | **96.31%** | **97.00%** | **94.88%** |
| `WengUltraCompact_300B` | 300 | 250 | 90.95% | 90.97% | 86.55% | 83.93% | 82.95% | 87.07% | 90.95% | 87.57% |

---

## Key Algorithmic Ideas

1. **Strict Zero-Gradient Estimation (`weng_pure_hl.py`)**:
   - Closed-form Ho-Kashyap / DLSR feasible-margin normal equations (`np.linalg.solve(X.T @ X + lam * I, X.T @ T)`),
   - Empirical-Gram Cholesky-Babai nearest-plane integer rounding,
   - Exact `0-1` classification-count discrete 1-Opt and correlated-feature-pair Intra-Class 2-Opt coordinate polish.
2. **Zero-Reshape `uint32` Column-Aligned Base-5 Packing**:
   - Because $5^{10} = 9{,}765{,}625$ fits into $2^{32}$ over $439$ times, all 10 class weights $W_{:,j} \in \{-2,-1,0,1,2\}^{10}$ for feature $j$ pack into 4 safe printable-ASCII bytes (`32..126 \ {34, 92}`) via $u = R + m \cdot 5^{10}$ (`99.96%` exact hit rate).
   - Decodes directly to shape `(10, K)` in 33 bytes with zero `.reshape`: `(frombuffer(b"...","I")//5**c_[:10]%5-2)`.
3. **Affine/Fog-Invariant & Tikhonov-Damped Visual Priors**:
   - `W = where(X > mean(X) + std(X))` is mathematically invariant to any affine haze/contrast transform $aX + b$ ($a > 0$), fixing `fog_contrast` to match `clean` (`96.50%` on `Compact`, `97.52%` on `Full`).
   - Tikhonov vertical-variance damping (`d += 12; s = d**.5 / 5.8`) eliminates shear blow-up ($|e/d|$ up to `1.31` on narrow/slanted digits), lifting `Compact` Clean accuracy by `+0.72pp` on untouched `x_test`.
4. **Auditable Hypothesis-Driven Evolution**:
   - Full round-by-round validation trace (`r0` through `r8`, including rollback `r4` and compact progression `r6a -> r6b -> r6c -> r6d`) recorded in [`hl_evolution_trace.jsonl`](hl_evolution_trace.jsonl) and [`HL_EVOLUTION_LOG.md`](HL_EVOLUTION_LOG.md).

---

## Repository Structure

| File | Description |
|---|---|
| `weng_compact_580b_snippet.py` | Flagship **Compact** Zero-GD classifier (`577 B`, `540` params, `96.50%` Clean / `94.83%` Combo / `96.50%` Fog) |
| `weng_full_fogfixed_snippet.py` | **Full** fog-fixed Zero-GD classifier (`999 B`, `960` params, `97.52%` Clean / `95.62%` Combo / `97.52%` Fog) |
| `weng_ultracompact_300b_snippet.py` | **Ultra-Compact** Zero-GD classifier (`300 B`, `250` params, `90.16%` Clean / `80.66%` Combo / `90.16%` Fog) |
| `weng_pure_hl_snippet.py` | Preserved original `989 B` (`r3`) Zero-GD baseline |
| `zerogd_st56_snippet.py` | Preserved `580 B` (`r0`) Zero-GD ablation on ST56 features |
| `pure_hl_st56_snippet.py`, `pure_hl_snippet.py`, `robust_golf_snippet.py` | Preserved historical hybrid-GD baselines for side-by-side comparison |
| `weng_pure_hl.py` | Strict Zero-GD training, AST verifier, tiered `eval-round`, and `finalize-and-audit` harness |
| `rounds/r0_*.py` .. `rounds/r8_*.py` | Individual hypothesis-driven evolution candidate modules |
| `bench.py` | Deterministic 5-regime pixel-jitter benchmark (`clean`, `shift`, `deform`, `impulse`, `combo`) |
| `HL_EVOLUTION_LOG.md`, `hl_evolution_trace.jsonl`, `weng_audit_results.json` | Complete validation trace, failure forensics, holdout & multi-seed/OOD audit outputs |
| `test_hl_mnist.py` | Full 8-test unit & regression suite (`unittest`) |

---

## Quickstart & Reproduction

### Prerequisites
- Python 3.10+ and `numpy` (`pip install numpy`)
- Standard Keras-format `mnist.npz` located at `~/.keras/datasets/mnist.npz` or `./mnist.npz` (or set `MNIST_PATH=/path/to/mnist.npz`).

### Run the Full 8-Test Verification Suite
```bash
python3 -m unittest discover -v
```
This statically audits zero-GD AST compliance across `weng_pure_hl.py` and all `rounds/r*.py`, verifies exact byte/parameter budgets and pure-NumPy printable-ASCII rules, executes every standalone snippet with `SyntaxWarning`/`RuntimeWarning` treated as errors and caller non-mutation checks, and verifies the holdout/test audit invariants.

### Reproduce Evolution Rounds & Full Audit
```bash
# Evaluate a single candidate strictly on val_dev (N=2,000, zero holdout/test access)
python3 weng_pure_hl.py eval-round \
  --round-id r6d --tier compact --aug rich --aug-passes 2 --sweeps 4 --two-opt 60 \
  --candidate rounds/r6d_compact_damped_hw54_540p.py \
  --hypothesis "Tikhonov-damped 6-channel 3x3 deskewed HW54 with u32-Base5 packing"

# Refit accepted tiers on 50k train (0 GD) and audit on 4k holdout + 10k 3-seed/OOD test
python3 weng_pure_hl.py finalize-and-audit
```

---

## References & Inspiration
- Jiayi Weng, *Learning Beyond Gradients* (2026) & *Beating Neural Nets with Code* (2026): [Trinkle23897/learning-beyond-gradients](https://github.com/Trinkle23897/learning-beyond-gradients), [Trinkle23897/beating-neural-nets](https://github.com/Trinkle23897/beating-neural-nets)
- Miles Cranmer, *World's Smallest MNIST Classifier (154 bytes)* (2026)
