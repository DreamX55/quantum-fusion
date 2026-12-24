# Frozen Checkpoint: `baseline_v3_parity_crop30`

**Date Frozen:** 2026-12-24  
**Base Git Commit:** `5b49e8e` (`main`) — snapshot stored locally without altering git history  
**Adopted Paper Framing:** Resource-constrained adaptive classical–quantum representation learning under strict parameter parity (`0.0000%` mismatch vs. RFF classical surrogate), where the quantum–classical hybrid achieves comparable diagnostic classification AUC to its matched classical counterpart without classical collapse. No claim of unconditional quantum superiority or quantum advantage.

---

## 1. Frozen Configuration & Hyperparameters

- **Dataset:** BraTS2021 (`data/brats2021`, 150 subjects: 120 train / 30 val, `val_ratio=0.20`)
- **Modalities:** `['t1', 't1ce', 't2', 'flair']` (`M = 4`)
- **Preprocessing:** Per-modality foreground z-score normalization, MONAI `CropForegroundd` (`select_fn=_nonzero_fg`, `margin=4`), `Resized((64, 64, 64), mode=["trilinear", "nearest"])`
- **Train Augmentation:** Random flips along axes `(1, 2, 3)` (p=0.5 each) + random intensity scale `[0.9, 1.1]` (p=0.5)
- **Classification Label:** `label_mode="et_burden"` (`et_voxels > train_median`)
  - Seed 42 median: `18116.00` (Val `0:11 / 1:19`)
  - Seed 101 median: `20284.50` (Val `0:19 / 1:11`)
  - Seed 2024 median: `18857.00` (Val `0:14 / 1:16`)
- **Architecture:** `UnifiedBraTSDualHeadModel` (`n_qubits=8`, `n_layers=3`, `latent_dim=32`, `num_classes=2`, `use_pre_film_norm=True`)
  - Encoder: 3-block shared GroupNorm 3D CNN (`1 -> 8 -> 16 -> 32`)
  - Pooling: `spatial_attn` (`Conv3d(32, 1, 1)` + softmax), `F_peak = f_stack.amax(dim=0)`, attention-weighted `f_std_pool`, `LayerNorm(64)` (`pool_norm`)
  - Compressor: `Linear(64, 24)`
  - Router: `AdaptiveLevel2Router` (`64 -> 16 -> 8`, Sigmoid, per-feature $\alpha \in [0, 1]^{B \times 8}$)
  - Branches: `RFFSurrogateBottleneck` (24 trainable params + 600 frozen buffers) vs. `BatchedQuantumBranchBottleneck` (24 trainable params, 8 qubits, 3 re-uploading layers)
  - Total Trainable Parameters: **`38,932`** (`adaptive_cc_rff` and `adaptive_cq`, `0.0000%` delta); **`37,732`** (`fixed_cq`, `classical_rff`, `classical_elem`)
- **Loss:** `DualTaskLoss` (`lambda_seg=1.0`, `lambda_cls=3.0`, `lambda_init=1.0`, `lambda_min=0.01`, `decay_epochs=15`, `beta_q=0.02`, `q_cost_scale=1.0`)
- **Optimizer & Schedule:** Adam (`lr=1e-3`, `weight_decay=1e-4`), `CosineAnnealingLR(T_max=30, eta_min=1e-6)`
- **Training:** `epochs=30`, `batch_size=4`, `seeds=[42, 101, 2024]`
- **Checkpoint Metric:** `0.5 * val_dice + 0.5 * val_auc`
- **Hardware:** Apple Silicon M2 Pro (`mps` backend, PyTorch + PennyLane CPU `float32` bridge)

---

## 2. Verified 3-Seed Results (`results/multiseed_crop30.json`)

### Best-Epoch Checkpoints

| Seed | Model | Best Ep | Val DSC (`zero_z` / `no_film`) | Val IoU | Val AUC | Val Acc | Val F1 | Mean $\bar{\alpha}$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 42 | `adaptive_cc_rff` | 27 | 0.7830 *(0.7838 / 0.7842)* | 0.6450 | 0.6555 | 0.6667 | 0.7368 | 0.0680 |
| 42 | `adaptive_cq` | 27 | 0.7607 *(0.7632 / 0.7666)* | 0.6158 | 0.6364 | 0.6667 | 0.7368 | 0.6723 |
| 101 | `adaptive_cc_rff` | 20 | 0.7256 *(0.7237 / 0.7245)* | 0.5703 | 0.7703 | 0.5000 | 0.5714 | 0.2877 |
| 101 | `adaptive_cq` | 8 | 0.6825 *(0.6807 / 0.6810)* | 0.5196 | 0.7895 | 0.4667 | 0.5556 | 0.5287 |
| 2024 | `adaptive_cc_rff` | 30 | 0.7204 *(0.7190 / 0.7174)* | 0.5721 | 0.6964 | 0.7000 | 0.7273 | 0.3559 |
| 2024 | `adaptive_cq` | 23 | 0.7207 *(0.7127 / 0.7111)* | 0.5725 | 0.7098 | 0.5667 | 0.4800 | 0.7106 |

### Aggregate Mean $\pm$ Population Std (`ddof=0`) — Best Epoch

| Model | Val DSC | Val IoU | Val AUC | Val Acc | Val F1 | Mean $\bar{\alpha}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `adaptive_cc_rff` | **0.7430 ± 0.0283** | **0.5958 ± 0.0348** | 0.7074 ± 0.0475 | **0.6222 ± 0.0875** | **0.6785 ± 0.0758** | 0.2372 ± 0.1229 |
| `adaptive_cq` | 0.7213 ± 0.0319 | 0.5693 ± 0.0393 | **0.7119 ± 0.0625** | 0.5667 ± 0.0816 | 0.5908 ± 0.1078 | 0.6372 ± 0.0783 |

### Aggregate Mean $\pm$ Population Std (`ddof=0`) — Epoch 30 Final

| Model | Val DSC | Val AUC | Val Acc | Mean $\bar{\alpha}$ |
| :--- | :---: | :---: | :---: | :---: |
| `adaptive_cc_rff` | **0.7472 ± 0.0253** | **0.6979 ± 0.0352** | **0.6889 ± 0.0157** | 0.2310 ± 0.1217 |
| `adaptive_cq` | 0.7351 ± 0.0182 | 0.6841 ± 0.0499 | 0.6778 ± 0.0157 | 0.6960 ± 0.0277 |

---

## 3. Known Limitations Logged at This Checkpoint

1. **Branch Output Scale Mismatch:** On Seed 42 (`unified_crop30_*.pt`), `adaptive_cq` quantum branch output std (`0.363–0.402`) is ~15× larger than its RFF branch output std (`0.024–0.025`), confounding whether `alpha ≈ 0.64–0.70` reflects quantum representational utility or higher output amplitude.
2. **Weak FiLM Participation on Segmentation:** Across Seeds 42 and 101, `NoFiLMDSC` matches or exceeds `NormDSC`; only Seed 2024 `adaptive_cq` showed `+0.0096` DSC over `no_film`.
3. **Proxy Classification Label:** `et_burden` is derived from the segmentation mask (`et_voxels > median`) rather than clinical pathology/grade labels (HGG/LGG, IDH, or MGMT).
4. **Best-Epoch Checkpoint Selection Noise:** Combining `0.5 * val_dice + 0.5 * val_auc` selected Epoch 8 on Seed 101 `adaptive_cq` (AUC `0.7895`, Acc `0.4667`).
5. **Single Shared Encoder Without Modality IDs:** `encode_multimodal` applies one shared 3D CNN to all 4 MRI sequences with no modality conditioning.

---

## 4. Contents & Restore Instructions

- `code/src/` — exact copy of all 10 source files used for this checkpoint
- `results/` — `multiseed_crop30.json` plus all diagnostic runs leading to it (`cls_fix_test.json`, `cls_only_et_burden.json`, `cls_joint_et_burden.json`, `cls_crop_30ep.json`)
- `weights/` — all 6 `.pt` checkpoints (`unified_crop30_{adaptive_cc_rff,adaptive_cq}.pt`, `s101`, `s2024`; git-ignored via `*.pt`)
- `SHA256SUMS.txt` — integrity checksums for every archived file

### Verify Integrity
```zsh
(cd snapshots/baseline_v3_parity_crop30 && shasum -a 256 -c SHA256SUMS.txt)
```

### Restore Code to This Checkpoint
```zsh
cp snapshots/baseline_v3_parity_crop30/code/src/*.py src/
```
