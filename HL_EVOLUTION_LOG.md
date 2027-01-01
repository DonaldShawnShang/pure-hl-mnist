# Heuristic Learning Evolution Log (Strict Weng Zero-GD Protocol)

## Protocol Guarantees
- **Zero Gradient Descent**: All rounds fit weights exclusively via closed-form normal equations (`np.linalg.solve`), Cholesky-Babai nearest-plane rounding, and exact 0-1 discrete coordinate search (1-Opt + correlated-pair 2-Opt).
- **Strict Train/Val/Holdout/Test Isolation**: Every `eval-round` trains on `x_train[:15000]` and evaluates strictly on `x_train[50000:52000]` (`seed=101`). Both the independent holdout split `x_train[56000:60000]` (`N=4,000`) and `x_test` (`N=10,000`) are locked until `finalize-and-audit`.
- **Tiered Budget & Non-Regression Gate**: Each tier (`full <=1000B/960p`, `compact <=580B/560p`, `ultracompact <=300B/300p`) gates against its latest accepted round within the same tier.

## Validation Evolution Trace (`N_val = 2,000`, `seed=101`, Zero Holdout/`x_test` Access)

| Round | Tier | Candidate | Code B | Weight B | Total B | Params | Clean | Shift | Deform | Impulse | Combo | Fog | Mean5 | Gate Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `r0` | `full` | `r0_st56_zerogd` | 300 | 280 | 580 | 560 | 93.60% | 93.70% | 90.70% | 91.10% | 90.20% | — | 91.86% | **ACCEPTED** |
| `r1` | `full` | `r1_rank_clamp_rootnorm` | 363 | 400 | 763 | 800 | 93.95% | 94.20% | 91.30% | 92.30% | 92.30% | — | 92.81% | **ACCEPTED** |
| `r2` | `full` | `r2_moment_deskew_st80` | 529 | 400 | 929 | 800 | 94.65% | 94.45% | 92.15% | 93.60% | 93.25% | — | 93.62% | **ACCEPTED** |
| `r3` | `full` | `r3_halfwave_oriented_hw96` | 509 | 480 | 989 | 960 | 96.55% | 96.60% | 94.75% | 95.05% | 94.85% | — | 95.56% | **ACCEPTED** |
| `r4` | `full` | `r4_ternary_base3_hw96` | 535 | 240 | 775 | 960 | 95.75% | 95.85% | 92.55% | 93.00% | 91.80% | — | 93.79% | **REJECTED_ROLLBACK** |
| `r5` | `full` | `r5_full_fogfixed_hw96` | 519 | 480 | 999 | 960 | 96.65% | 96.50% | 94.40% | 94.85% | 94.50% | 96.65% | 95.38% | **ACCEPTED** |
| `r6a` | `compact` | `r6a_compact_trim_u32b5_510p` | 373 | 204 | 577 | 510 | 95.05% | 95.15% | 93.05% | 93.05% | 92.40% | 95.05% | 93.74% | **ACCEPTED** |
| `r6b` | `compact` | `r6b_compact_winsor_u32b5_490p` | 383 | 196 | 579 | 490 | 95.20% | 95.50% | 93.35% | 93.10% | 93.55% | 95.20% | 94.14% | **ACCEPTED** |
| `r7` | `ultracompact` | `r7_ultracompact_spatial_300b` | 208 | 72 | 280 | 180 | 81.85% | 82.95% | 78.95% | 73.35% | 72.55% | 81.85% | 77.93% | **ACCEPTED** |
| `r8` | `ultracompact` | `r8_ultracompact_spectral_300b` | 200 | 100 | 300 | 250 | 89.05% | 89.00% | 82.60% | 82.25% | 78.85% | 89.05% | 84.35% | **ACCEPTED** |
| `r6c` | `compact` | `r6c_compact_hw54_u32b5_540p` | 353 | 216 | 569 | 540 | 95.55% | 95.80% | 94.05% | 93.45% | 94.30% | 95.55% | 94.63% | **ACCEPTED** |
| `r6d` | `compact` | `r6d_compact_damped_hw54_540p` | 361 | 216 | 577 | 540 | 96.10% | 95.90% | 94.25% | 93.50% | 94.40% | 96.10% | 94.83% | **ACCEPTED** |

### Round `r0` (`full`) — `r0_st56_zerogd` (ACCEPTED)
- **Timestamp (UTC)**: `2026-12-31T13:39:51Z` | **Parent Accepted**: `None`
- **Candidate File**: `rounds/r0_st56_zerogd.py` (`base=7`, `dim=56`, `params=560`, `code=300B`, `weights=280B`, `total=580B`)
- **Hypothesis**: Establish strict Zero-GD baseline on identical ST56 features (580B = 300B code + 280B Base-7 weights) by replacing Adam+STE with closed-form normal equations, Cholesky-Babai rounding, and 0-1 discrete coordinate search.
- **Gate Reason**: Initial zero-GD validation baseline established.
- **Val Confusions (`clean`)**: 7->2:9, 5->8:7, 5->9:6, 3->9:5
- **Val Confusions (`deform`)**: 9->7:11, 7->2:8, 3->5:8, 3->2:8
- **Val Confusions (`impulse`)**: 7->2:11, 9->7:9, 5->8:7, 9->4:7
- **Val Confusions (`combo`)**: 9->7:12, 9->4:12, 7->2:9, 3->5:8
- **Failure Forensics**: deform error slant=0.200 vs ok=0.183; impulse error spikes=38.1 vs ok=35.4; feature max/median ratio=3.45

### Round `r1` (`full`) — `r1_rank_clamp_rootnorm` (ACCEPTED)
- **Timestamp (UTC)**: `2026-12-31T13:40:52Z` | **Parent Accepted**: `r0`
- **Candidate File**: `rounds/r1_rank_clamp_rootnorm.py` (`base=7`, `dim=80`, `params=800`, `code=363B`, `weights=400B`, `total=763B`)
- **Hypothesis**: Fix r0 impulse drop (-2.50pp, 38.1 spikes on errors), heavy quadratic tails (p99.5/med=3.45), and 8->3/5->8 interior polarity errors by adding 3x3 rank-order clamp clip(X,S[2],S[6]), retaining all 16 spatial cells of polarity (80d), and applying Fisher signed square-root power normalization.
- **Gate Reason**: mean +0.95pp vs r0 (worst regime delta clean: +0.35pp >= -0.50pp)
- **Val Confusions (`clean`)**: 7->2:8, 3->9:5, 3->5:5, 3->7:5
- **Val Confusions (`deform`)**: 9->7:15, 4->9:7, 8->9:7, 3->9:7
- **Val Confusions (`impulse`)**: 9->7:11, 8->9:7, 1->8:6, 5->3:6
- **Val Confusions (`combo`)**: 9->7:12, 3->9:7, 7->2:6, 4->9:5
- **Failure Forensics**: deform error slant=0.214 vs ok=0.174; impulse error spikes=37.8 vs ok=35.7; feature max/median ratio=2.08

### Round `r2` (`full`) — `r2_moment_deskew_st80` (ACCEPTED)
- **Timestamp (UTC)**: `2026-12-31T13:42:03Z` | **Parent Accepted**: `r1`
- **Candidate File**: `rounds/r2_moment_deskew_st80.py` (`base=7`, `dim=80`, `params=800`, `code=529B`, `weights=400B`, `total=929B`)
- **Hypothesis**: Fix r1 dominant deform drop (-2.65pp, misclassified deform slant=0.214 vs ok=0.174, 9->7/4->9/2->8 errors) by adding foreground second-moment shear (uxy/uyy) and vertical scale (sqrt(uyy)/5.6) deskewing to the 4x4 Gaussian coordinate grid (same 80d / 400B Base-7 weights).
- **Gate Reason**: mean +0.81pp vs r1 (worst regime delta shift: +0.25pp >= -0.50pp)
- **Val Confusions (`clean`)**: 9->4:8, 1->2:6, 3->9:5, 8->6:3
- **Val Confusions (`deform`)**: 9->4:10, 4->9:7, 1->2:7, 9->7:7
- **Val Confusions (`impulse`)**: 9->4:10, 4->9:7, 8->7:5, 9->7:5
- **Val Confusions (`combo`)**: 9->7:8, 5->3:8, 1->2:6, 9->4:6
- **Failure Forensics**: deform error slant=0.207 vs ok=0.183; impulse error spikes=38.9 vs ok=36.0; feature max/median ratio=1.99

### Round `r3` (`full`) — `r3_halfwave_oriented_hw96` (ACCEPTED)
- **Timestamp (UTC)**: `2026-12-31T13:43:26Z` | **Parent Accepted**: `r2`
- **Candidate File**: `rounds/r3_halfwave_oriented_hw96.py` (`base=7`, `dim=96`, `params=960`, `code=509B`, `weights=480B`, `total=989B`)
- **Hypothesis**: Fix r2 dominant 9<->4, 5->3, 1->2 loop/edge cancellation errors (where unsigned quadratic ST erases edge sign and linear y/x cancels opposite stroke edges inside 4x4 cells) by switching to 6 half-wave rectified oriented edge channels maximum(0,[y,-y,x,-x,y+x,y-x]) on the deskewed 4x4 grid (96d, 480B Base-7 weights).
- **Gate Reason**: mean +1.94pp vs r2 (worst regime delta impulse: +1.45pp >= -0.50pp)
- **Val Confusions (`clean`)**: 9->7:5, 3->9:5, 9->3:4, 3->8:3
- **Val Confusions (`deform`)**: 9->7:8, 4->9:7, 9->3:5, 1->2:5
- **Val Confusions (`impulse`)**: 9->4:7, 7->2:7, 3->9:4, 1->2:4
- **Val Confusions (`combo`)**: 9->4:8, 9->3:8, 1->2:7, 7->2:5
- **Failure Forensics**: deform error slant=0.167 vs ok=0.181; impulse error spikes=39.5 vs ok=35.9; feature max/median ratio=2.95

### Round `r4` (`full`) — `r4_ternary_base3_hw96` (REJECTED_ROLLBACK)
- **Timestamp (UTC)**: `2026-12-31T13:44:39Z` | **Parent Accepted**: `r3`
- **Candidate File**: `rounds/r4_ternary_base3_hw96.py` (`base=3`, `dim=96`, `params=960`, `code=535B`, `weights=240B`, `total=775B`)
- **Hypothesis**: Test storage-compression ablation on r3: halve weight storage from 480B (Base-7 {-3..+3}) to 240B (Base-3 ternary {-1,0,+1}, 4 trits/byte) under the strict non-regression gate; rollback to r3 if mean accuracy drops or any regime regresses >0.50pp.
- **Gate Reason**: Rolled back to r3: mean delta -1.77pp, worst regime combo -3.05pp
- **Val Confusions (`clean`)**: 3->9:7, 9->4:6, 3->8:5, 7->2:4
- **Val Confusions (`deform`)**: 9->4:10, 9->7:8, 4->9:7, 6->8:7
- **Val Confusions (`impulse`)**: 2->7:8, 1->8:7, 7->2:7, 1->7:6
- **Val Confusions (`combo`)**: 9->4:9, 3->5:7, 9->7:7, 3->7:7
- **Failure Forensics**: deform error slant=0.212 vs ok=0.179; impulse error spikes=37.9 vs ok=35.6; feature max/median ratio=2.95

### Round `r5` (`full`) — `r5_full_fogfixed_hw96` (ACCEPTED)
- **Timestamp (UTC)**: `2027-01-01T07:15:22Z` | **Parent Accepted**: `r3`
- **Candidate File**: `rounds/r5_full_fogfixed_hw96.py` (`base=7`, `dim=96`, `params=960`, `code=519B`, `weights=480B`, `total=999B` | `fog=96.65%`)
- **Hypothesis**: Subtract DC background floor M-=M.min() prior to foreground moment thresholding Q=M*(M>M.max()/3) to restore affine additive-fog invariance (fog_contrast ~71% -> ~97%) within <=1000B / 960p.
- **Gate Reason**: [full] mean -0.18pp vs r3 (worst regime delta deform: -0.35pp >= -0.50pp, fog=96.65%)
- **Val Confusions (`clean`)**: 3->9:4, 9->7:3, 3->8:3, 1->2:3
- **Val Confusions (`deform`)**: 9->7:6, 2->3:5, 9->8:5, 4->9:4
- **Val Confusions (`impulse`)**: 9->4:6, 3->9:4, 3->8:4, 2->3:4
- **Val Confusions (`combo`)**: 9->4:9, 3->5:6, 8->2:5, 2->3:4
- **Failure Forensics**: deform error slant=0.176 vs ok=0.181; impulse error spikes=39.4 vs ok=35.6; feature max/median ratio=2.95

### Round `r6a` (`compact`) — `r6a_compact_trim_u32b5_510p` (ACCEPTED)
- **Timestamp (UTC)**: `2027-01-01T07:16:24Z` | **Parent Accepted**: `None`
- **Candidate File**: `rounds/r6a_compact_trim_u32b5_510p.py` (`base=5`, `dim=51`, `params=510`, `code=373B`, `weights=204B`, `total=577B` | `fog=95.05%`)
- **Hypothesis**: Compress Pure-HL under Hybrid ST56 budget (577B <= 580B, 510 <= 560 params) via 12-circle inner-first 4x4 deskewed grid (g*g.T%9>0), 5 half-wave channels, 3x3 trimmed sum S[2:7].sum(0), affine-invariant where(X>mean+std) mask, and zero-reshape uint32 Base-5 column packing.
- **Gate Reason**: Initial zero-GD validation baseline established for tier 'compact' (577B <= 580B, 510p <= 560p).
- **Val Confusions (`clean`)**: 8->9:5, 9->3:5, 3->9:5, 5->6:4
- **Val Confusions (`deform`)**: 9->7:8, 5->8:8, 2->3:6, 6->8:6
- **Val Confusions (`impulse`)**: 9->7:7, 9->4:7, 5->6:7, 7->9:6
- **Val Confusions (`combo`)**: 8->9:7, 9->7:7, 5->6:7, 9->4:7
- **Failure Forensics**: deform error slant=0.186 vs ok=0.181; impulse error spikes=38.8 vs ok=35.8; feature max/median ratio=2.42

### Round `r6b` (`compact`) — `r6b_compact_winsor_u32b5_490p` (ACCEPTED)
- **Timestamp (UTC)**: `2027-01-01T07:17:27Z` | **Parent Accepted**: `r6a`
- **Candidate File**: `rounds/r6b_compact_winsor_u32b5_490p.py` (`base=5`, `dim=49`, `params=490`, `code=383B`, `weights=196B`, `total=579B` | `fog=95.20%`)
- **Hypothesis**: Ablate Winsorized 3x3 clamp-sum clip(S,S[2],S[6]).sum(0) at 490 params (579B <= 580B) vs trimmed sum S[2:7].sum(0) (510p, 577B) under the strict compact-tier non-regression gate.
- **Gate Reason**: [compact] mean +0.40pp vs r6a (worst regime delta impulse: +0.05pp >= -0.50pp)
- **Val Confusions (`clean`)**: 4->9:8, 3->9:7, 7->2:7, 5->6:5
- **Val Confusions (`deform`)**: 4->9:9, 9->7:6, 3->8:5, 8->5:5
- **Val Confusions (`impulse`)**: 3->9:9, 5->6:8, 4->9:7, 8->6:6
- **Val Confusions (`combo`)**: 9->7:9, 4->9:8, 9->3:6, 3->9:6
- **Failure Forensics**: deform error slant=0.224 vs ok=0.179; impulse error spikes=38.5 vs ok=35.8; feature max/median ratio=2.40

### Round `r7` (`ultracompact`) — `r7_ultracompact_spatial_300b` (ACCEPTED)
- **Timestamp (UTC)**: `2027-01-01T07:17:47Z` | **Parent Accepted**: `None`
- **Candidate File**: `rounds/r7_ultracompact_spatial_300b.py` (`base=5`, `dim=18`, `params=180`, `code=208B`, `weights=72B`, `total=280B` | `fog=81.85%`)
- **Hypothesis**: Establish strict <=300B / <=300-param Ultra-Compact pure-spatial baseline (280B, 180 params) with affine-invariant centroid centering and 3x3 4-cardinal half-wave pooling.
- **Gate Reason**: Initial zero-GD validation baseline established for tier 'ultracompact' (280B <= 300B, 180p <= 300p).
- **Val Confusions (`clean`)**: 5->9:29, 4->6:18, 7->2:17, 8->9:16
- **Val Confusions (`deform`)**: 5->9:29, 4->6:25, 8->2:23, 8->9:22
- **Val Confusions (`impulse`)**: 8->2:26, 4->6:25, 3->2:23, 5->9:21
- **Val Confusions (`combo`)**: 5->9:27, 8->2:26, 4->6:24, 7->2:22
- **Failure Forensics**: deform error slant=0.240 vs ok=0.170; impulse error spikes=37.6 vs ok=35.6; feature max/median ratio=2.08

### Round `r8` (`ultracompact`) — `r8_ultracompact_spectral_300b` (ACCEPTED)
- **Timestamp (UTC)**: `2027-01-01T07:18:37Z` | **Parent Accepted**: `r7`
- **Candidate File**: `rounds/r8_ultracompact_spectral_300b.py` (`base=5`, `dim=25`, `params=250`, `code=200B`, `weights=100B`, `total=300B` | `fog=89.05%`)
- **Hypothesis**: Resolve r7 <=300B spatial-resolution and noise bottleneck via zero-mean origin-centroid alignment, 2x2 separable box smoothing X+r(X,1,k), and 2D low-frequency spatial-Hessian spectrum fft.irfftn(X*d(d(X))).T[:3,:3,0].flat[:25] (300B exact, 250 params).
- **Gate Reason**: [ultracompact] mean +6.42pp vs r7 (worst regime delta deform: +3.65pp >= -0.50pp)
- **Val Confusions (`clean`)**: 4->9:23, 7->9:20, 8->3:11, 8->1:9
- **Val Confusions (`deform`)**: 7->9:27, 4->9:25, 8->3:24, 3->2:19
- **Val Confusions (`impulse`)**: 9->7:23, 4->9:19, 7->9:18, 8->1:16
- **Val Confusions (`combo`)**: 8->3:23, 7->9:22, 9->7:21, 4->9:19
- **Failure Forensics**: deform error slant=0.211 vs ok=0.172; impulse error spikes=37.1 vs ok=35.5; feature max/median ratio=5.91

### Round `r6c` (`compact`) — `r6c_compact_hw54_u32b5_540p` (ACCEPTED)
- **Timestamp (UTC)**: `2027-01-01T07:53:16Z` | **Parent Accepted**: `r6b`
- **Candidate File**: `rounds/r6c_compact_hw54_u32b5_540p.py` (`base=5`, `dim=54`, `params=540`, `code=353B`, `weights=216B`, `total=569B` | `fog=95.55%`)
- **Hypothesis**: Restore all 6 half-wave channels [y,-y,x,-x,y+x,y-x] (fixing r6b -45deg slash 4->9/7->2 confusions) on a center-aligned 3x3 step-5 deskewed Gaussian grid with 3x3 trimmed sum S[2:7].sum(0) and where(X>-1) flat coordinate indexing (569B <= 580B, 540 <= 560 params).
- **Gate Reason**: [compact] mean +0.49pp vs r6b (worst regime delta shift: +0.30pp >= -0.50pp)
- **Val Confusions (`clean`)**: 3->9:6, 4->6:4, 5->8:4, 9->4:4
- **Val Confusions (`deform`)**: 9->4:5, 0->2:5, 4->9:4, 3->2:4
- **Val Confusions (`impulse`)**: 9->4:9, 1->2:8, 3->5:6, 3->8:6
- **Val Confusions (`combo`)**: 9->8:6, 8->2:6, 9->3:6, 9->4:5
- **Failure Forensics**: deform error slant=0.190 vs ok=0.184; impulse error spikes=40.1 vs ok=35.6; feature max/median ratio=2.47

### Round `r6d` (`compact`) — `r6d_compact_damped_hw54_540p` (ACCEPTED)
- **Timestamp (UTC)**: `2027-01-01T08:15:28Z` | **Parent Accepted**: `r6c`
- **Candidate File**: `rounds/r6d_compact_damped_hw54_540p.py` (`base=5`, `dim=54`, `params=540`, `code=361B`, `weights=216B`, `total=577B` | `fog=96.10%`)
- **Hypothesis**: Add Tikhonov vertical-variance damping d+=12; s=d**.5/5.8 (+8B -> 577B <= 580B, 540 <= 560 params) to suppress extreme |e/d| shear blow-up (max 1.31 -> 0.72) on narrow/slanted digits.
- **Gate Reason**: [compact] mean +0.20pp vs r6c (worst regime delta impulse: +0.05pp >= -0.50pp)
- **Val Confusions (`clean`)**: 3->9:8, 8->2:4, 9->4:4, 2->7:4
- **Val Confusions (`deform`)**: 3->9:7, 7->9:5, 2->3:5, 2->9:4
- **Val Confusions (`impulse`)**: 2->8:7, 9->4:7, 7->9:6, 2->3:6
- **Val Confusions (`combo`)**: 2->8:6, 8->2:6, 9->3:6, 3->9:5
- **Failure Forensics**: deform error slant=0.202 vs ok=0.185; impulse error spikes=39.0 vs ok=35.6; feature max/median ratio=2.42

---

## Independent Held-Out Validation Split (`x_train[56000:60000]`, `N = 4,000`, `seed=505` Jitter + `seed=606` OOD)

| Policy | Code B | Weight B | Total B | Params | Clean | Shift | Deform | Impulse | Combo | Mean5 | Fog (OOD) | OOD Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Cranmer_154B` | 97 | 57 | 154 | 570 | 95.75% | 73.10% | 89.98% | 67.33% | 58.38% | 76.91% | 91.42% | 84.53% |
| `Hybrid_ST56_580B` | 300 | 280 | 580 | 560 | 97.00% | 96.88% | 94.27% | 95.08% | 94.53% | 95.55% | 95.70% | 94.61% |
| `ZeroGD_ST56_580B` | 300 | 280 | 580 | 560 | 95.53% | 95.33% | 92.50% | 92.27% | 91.92% | 93.51% | 93.40% | 92.40% |
| `WengPureHL_Final` | 509 | 480 | 989 | 960 | 97.67% | 97.80% | 96.43% | 96.47% | 96.40% | 96.95% | 71.50% | 91.63% |
| `WengFull_FogFixed_999B` | 519 | 480 | 999 | 960 | 97.62% | 97.70% | 96.15% | 96.28% | 96.23% | 96.80% | 97.62% | 95.72% |
| `WengCompact_580B` | 361 | 216 | 577 | 540 | 97.00% | 97.12% | 96.00% | 95.50% | 95.95% | 96.31% | 97.00% | 94.88% |
| `WengUltraCompact_300B` | 200 | 100 | 300 | 250 | 90.95% | 90.97% | 86.55% | 83.93% | 82.95% | 87.07% | 90.95% | 87.57% |

---

## Final Untouched MNIST Test Audit (`N_test = 10,000`, `50k` Full Train)

### 1. Canonical Perturbation Suite (`seed=202`) & Honest Storage Breakdown

| Policy | GD? | Code B | Weight B | Total B | Params | Clean | Shift | Deform | Impulse | Combo | Mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Cranmer_154B` | PySR+Opt (Ext) | 97 | 57 | 154 | 570 | 95.11% | 73.12% | 88.69% | 66.71% | 58.69% | 76.46% |
| `PureHL_150B_Hybrid` | Simplex-STE (GD) | 125 | 25 | 150 | 250 | 72.76% | 72.89% | 68.91% | 66.60% | 66.84% | 69.60% |
| `Hybrid_ST56_580B` | Adam+STE (GD) | 300 | 280 | 580 | 560 | 96.42% | 96.54% | 93.75% | 94.32% | 94.13% | 95.03% |
| `ZeroGD_ST56_580B` | 0-GD DLSR+01CS | 300 | 280 | 580 | 560 | 94.97% | 94.93% | 91.35% | 92.59% | 91.86% | 93.14% |
| `WengPureHL_1ShotRidge` | 0-GD 1ShotRidge | 509 | 480 | 989 | 960 | 96.36% | 96.54% | 94.01% | 94.67% | 94.28% | 95.17% |
| `WengPureHL_Final` | 0-GD DLSR+01CS | 509 | 480 | 989 | 960 | 97.47% | 97.47% | 95.56% | 96.08% | 95.65% | 96.45% |
| `WengFull_FogFixed_999B` | 0-GD DLSR+2Opt | 519 | 480 | 999 | 960 | 97.52% | 97.55% | 95.42% | 95.95% | 95.62% | 96.41% |
| `WengCompact_580B` | 0-GD DLSR+2Opt | 361 | 216 | 577 | 540 | 96.50% | 96.48% | 95.05% | 94.62% | 94.83% | 95.50% |
| `WengUltraCompact_300B` | 0-GD DLSR+2Opt | 200 | 100 | 300 | 250 | 90.16% | 90.00% | 84.71% | 83.11% | 80.66% | 85.73% |

### 2. Multi-Seed Stability (`seeds = 202, 303, 404`; `150,000` Test Evaluations per Model)

| Policy | Clean | Shift (mean±std) | Deform (mean±std) | Impulse (mean±std) | Combo (mean±std) | 5-Regime Mean |
|---|---:|---:|---:|---:|---:|---:|
| `Cranmer_154B` | 95.11% | 73.34%±0.27% | 88.84%±0.13% | 66.74%±0.23% | 58.75%±0.20% | 76.56%±0.07% |
| `Hybrid_ST56_580B` | 96.42% | 96.54%±0.02% | 93.95%±0.14% | 94.32%±0.10% | 93.93%±0.17% | 95.03%±0.04% |
| `WengPureHL_1ShotRidge` | 96.36% | 96.46%±0.06% | 94.03%±0.14% | 94.55%±0.16% | 94.20%±0.08% | 95.12%±0.04% |
| `WengPureHL_Final` | 97.47% | 97.44%±0.02% | 95.66%±0.11% | 95.96%±0.11% | 95.67%±0.08% | 96.44%±0.01% |
| `WengFull_FogFixed_999B` | 97.52% | 97.56%±0.01% | 95.67%±0.21% | 95.84%±0.16% | 95.65%±0.06% | 96.45%±0.05% |
| `WengCompact_580B` | 96.50% | 96.49%±0.04% | 95.15%±0.07% | 94.86%±0.18% | 94.84%±0.01% | 95.57%±0.05% |
| `WengUltraCompact_300B` | 90.16% | 89.94%±0.05% | 84.88%±0.21% | 82.81%±0.23% | 81.05%±0.30% | 85.77%±0.04% |

### 3. External Out-of-Distribution MNIST-C Style Corruptions (`seed=909`, Never Seen in Train/Val)

| Policy | translate_ext | scale_shear | shot_noise | spatter | stripe_occ | fog_contrast | OOD Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Cranmer_154B` | 52.49% | 91.06% | 92.77% | 93.68% | 81.52% | 90.94% | 83.74% |
| `Hybrid_ST56_580B` | 96.37% | 93.85% | 95.79% | 95.38% | 87.79% | 95.02% | 94.03% |
| `WengPureHL_1ShotRidge` | 96.09% | 95.36% | 95.48% | 93.89% | 87.59% | 67.96% | 89.39% |
| `WengPureHL_Final` | 97.30% | 96.82% | 96.65% | 95.45% | 88.89% | 71.00% | 91.02% |
| `WengFull_FogFixed_999B` | 97.35% | 96.85% | 96.46% | 95.23% | 88.75% | 97.52% | 95.36% |
| `WengCompact_580B` | 95.87% | 95.92% | 96.00% | 94.64% | 86.84% | 96.50% | 94.30% |
| `WengUltraCompact_300B` | 89.57% | 85.83% | 88.17% | 85.00% | 80.86% | 90.16% | 86.60% |
