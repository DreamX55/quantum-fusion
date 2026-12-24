import os
import sys
import time
import json
import copy
import random
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

os.environ["MPLCONFIGDIR"] = "/tmp"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

try:
    from dataset_brats import BraTS2021Dataset, get_brats_transforms
    from models_unified import UnifiedBraTSDualHeadModel
    from loss_dual_task import DualTaskLoss
    from metrics import compute_dice, compute_iou
except ImportError:
    from src.dataset_brats import BraTS2021Dataset, get_brats_transforms
    from src.models_unified import UnifiedBraTSDualHeadModel
    from src.loss_dual_task import DualTaskLoss
    from src.metrics import compute_dice, compute_iou


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.cuda.get_device_name(0)
    if torch.backends.mps.is_available():
        return torch.device("mps"), "Apple Silicon (MPS)"
    return torch.device("cpu"), "CPU"


class BraTSMemoryCache(Dataset):
    """RAM-cached BraTS2021 dataset with optional 3D augmentation and ET/WT binary labels."""
    def __init__(self, base_dataset, augment=False, corrupt_modalities=False, seed=42):
        self.base_dataset = base_dataset
        self.augment = augment
        self.corrupt_modalities = corrupt_modalities
        self.cache = [None] * len(base_dataset)
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        sample = self.cache[idx]
        if sample is None:
            it = self.base_dataset[idx]
            img = it["image"].as_subclass(torch.Tensor) if hasattr(it["image"], "as_subclass") else it["image"]
            msk = it["mask"].as_subclass(torch.Tensor) if hasattr(it["mask"], "as_subclass") else it["mask"]
            sample = {
                "image": img.clone().detach().float(),
                "mask": msk.clone().detach().float(),
                "et_ratio": float(it["et_ratio"]),
                "et_voxels": float(it.get("et_voxels", 0.0)),
                "wt_voxels": float(it.get("wt_voxels", 0.0)),
                "cls_label": torch.tensor(0, dtype=torch.long),
            }
            self.cache[idx] = sample

        img = sample["image"].clone()
        msk = sample["mask"].clone()
        if self.augment:
            for dim in (1, 2, 3):
                if random.random() < 0.5:
                    img = torch.flip(img, dims=(dim,))
                    msk = torch.flip(msk, dims=(dim,))
            if random.random() < 0.5:
                scale = random.uniform(0.9, 1.1)
                img = img * scale

        if self.corrupt_modalities and img.shape[0] > 1:
            # Simulate multimodal interference on auxiliary channels (channels 1..M-1)
            noise = torch.randn_like(img[1:]) * 0.45
            img[1:] = img[1:] + noise

        return {"image": img, "mask": msk, "cls_label": sample["cls_label"]}


def load_brats_splits(modalities, seed=42, augment_train=True, corrupt_val=False, corrupt_train=False, label_mode="et_burden"):
    t0 = time.time()
    raw_tr = BraTS2021Dataset("data/brats2021", modalities=modalities, split="train", val_ratio=0.20, seed=seed, transform=get_brats_transforms())
    raw_va = BraTS2021Dataset("data/brats2021", modalities=modalities, split="val", val_ratio=0.20, seed=seed, transform=get_brats_transforms())
    tr_ds = BraTSMemoryCache(raw_tr, augment=augment_train, corrupt_modalities=corrupt_train, seed=seed)
    va_ds = BraTSMemoryCache(raw_va, augment=False, corrupt_modalities=corrupt_val, seed=seed)

    label_key = {"et_ratio": "et_ratio", "et_burden": "et_voxels", "wt_burden": "wt_voxels"}[label_mode]
    for i in range(len(tr_ds)):
        _ = tr_ds[i]
    train_vals = [tr_ds.cache[i][label_key] for i in range(len(tr_ds))]
    med_val = float(np.median(train_vals))
    for i in range(len(tr_ds)):
        tr_ds.cache[i]["cls_label"] = torch.tensor(1 if tr_ds.cache[i][label_key] > med_val else 0, dtype=torch.long)

    c0_va, c1_va = 0, 0
    for i in range(len(va_ds)):
        _ = va_ds[i]
        lbl = 1 if va_ds.cache[i][label_key] > med_val else 0
        va_ds.cache[i]["cls_label"] = torch.tensor(lbl, dtype=torch.long)
        if lbl == 1:
            c1_va += 1
        else:
            c0_va += 1

    print(f"[Data] Mods={modalities} | Label={label_mode} (med={med_val:.2f}) | Train={len(tr_ds)}, Val={len(va_ds)} (Cls 0:{c0_va}/1:{c1_va}) in {time.time()-t0:.1f}s", flush=True)
    return tr_ds, va_ds


def train_one_epoch(model, loader, optimizer, criterion, device, is_adaptive, epoch):
    model.train()
    criterion.step_epoch(epoch)
    total_batches = len(loader)
    tot_loss, tot_cls, tot_seg, tot_qcost = 0.0, 0.0, 0.0, 0.0
    alphas_list = []

    for b_idx, batch in enumerate(loader):
        x = batch["image"].to(device)
        seg_t = batch["mask"].to(device)
        cls_t = batch["cls_label"].to(device)

        optimizer.zero_grad()
        seg_p, cls_p, alpha = model(x)
        if is_adaptive:
            criterion.step_batch(step=b_idx, steps_per_epoch=total_batches)
            loss, l_cls, l_seg, _, _, _, _ = criterion(seg_p, seg_t, cls_p, cls_t, alpha)
        else:
            loss, l_cls, l_seg, _, _, _, _ = criterion(seg_p, seg_t, cls_p, cls_t, None)
        loss.backward()
        optimizer.step()
        if device.type == "mps":
            torch.mps.synchronize()

        tot_loss += loss.item()
        tot_cls += l_cls.item()
        tot_seg += l_seg.item()
        tot_qcost += criterion.last_q_cost
        alphas_list.append(alpha.detach().cpu().numpy())

    alpha_cat = np.concatenate(alphas_list, axis=0)
    return {
        "loss": tot_loss / total_batches,
        "cls_loss": tot_cls / total_batches,
        "seg_loss": tot_seg / total_batches,
        "q_cost": tot_qcost / total_batches,
        "alpha_mean": float(alpha_cat.mean()),
        "alpha_std_dims": float(alpha_cat.mean(axis=0).std()),
    }


def evaluate_model(model, loader, criterion, device, ablate_mode="normal"):
    model.eval()
    dices, ious, probs, targets = [], [], [], []
    tot_loss, alphas_list = 0.0, []
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device)
            seg_t = batch["mask"].to(device)
            cls_t = batch["cls_label"].to(device)
            seg_p, cls_p, alpha = model(x, ablate_mode=ablate_mode)
            loss, _, _, _, _, _, _ = criterion(seg_p, seg_t, cls_p, cls_t, None)
            tot_loss += loss.item()
            dices.append(compute_dice(seg_p, seg_t, threshold=0.5))
            ious.append(compute_iou(seg_p, seg_t, threshold=0.5))
            p1 = torch.softmax(cls_p, dim=1)[:, 1].cpu().numpy().tolist()
            probs.extend(p1)
            targets.extend(cls_t.cpu().numpy().tolist())
            alphas_list.append(alpha.cpu().numpy())

    preds_bin = [1 if p >= 0.5 else 0 for p in probs]
    acc = float(accuracy_score(targets, preds_bin))
    f1 = float(f1_score(targets, preds_bin, zero_division=0))
    try:
        auc = float(roc_auc_score(targets, probs))
    except ValueError:
        auc = 0.5
    alpha_cat = np.concatenate(alphas_list, axis=0)
    return {
        "val_loss": tot_loss / len(loader),
        "val_dice": float(np.mean(dices)),
        "val_iou": float(np.mean(ious)),
        "val_acc": acc,
        "val_f1": f1,
        "val_auc": auc,
        "alpha_mean": float(alpha_cat.mean()),
        "alpha_vec": [round(float(v), 4) for v in alpha_cat.mean(axis=0)],
    }


def run_single_config(
    tag,
    branch_mode,
    tr_ds,
    va_ds,
    device,
    epochs=15,
    batch_size=2,
    lr=1e-3,
    seed=42,
    n_qubits=8,
    n_layers=3,
    lambda_seg=1.0,
    lambda_cls=3.0,
    beta_q=0.05,
    noise_p=0.0,
    ckpt_dir="checkpoints",
):
    set_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    is_adaptive = branch_mode.startswith("adaptive_")
    model = UnifiedBraTSDualHeadModel(
        branch_mode=branch_mode,
        n_qubits=n_qubits,
        n_layers=n_layers,
        noise_p=noise_p,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    q_scale = (n_qubits * n_layers) / 24.0
    criterion = DualTaskLoss(
        lambda_seg=lambda_seg,
        lambda_cls=lambda_cls,
        lambda_init=1.0,
        lambda_min=0.01,
        decay_epochs=max(1, epochs // 2),
        total_epochs=epochs,
        beta_q=beta_q,
        q_cost_scale=q_scale,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_score = -1.0
    best_state = None
    best_ep = 0
    history = []
    t_start = time.time()

    print(f"\n--- [{tag}] mode={branch_mode}, params={n_params:,}, N={n_qubits}, L={n_layers}, lam_seg={lambda_seg}, beta_q={beta_q}, noise_p={noise_p} ---", flush=True)
    for ep in range(epochs):
        t0 = time.time()
        tr_res = train_one_epoch(model, tr_loader, optimizer, criterion, device, is_adaptive, ep)
        scheduler.step()
        va_res = evaluate_model(model, va_loader, criterion, device, ablate_mode="normal")
        score = (0.5 * va_res["val_dice"] + 0.5 * va_res["val_auc"]) if lambda_seg > 0 else va_res["val_auc"]
        is_best = score > best_score
        if is_best:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_ep = ep + 1
        history.append({"epoch": ep + 1, "train": tr_res, "val": va_res, "time_s": round(time.time() - t0, 2)})
        if (ep + 1) % 5 == 0 or ep == 0 or (ep + 1) == epochs:
            print(
                f"  Ep [{ep+1:02d}/{epochs:02d}] TrLoss={tr_res['loss']:.4f} | "
                f"ValDSC={va_res['val_dice']:.4f} | ValAUC={va_res['val_auc']:.4f} | "
                f"ValAcc={va_res['val_acc']:.2f} | Alpha={va_res['alpha_mean']:.4f} "
                f"(std_d={tr_res['alpha_std_dims']:.4f}) ({time.time()-t0:.1f}s)",
                flush=True,
            )

    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"unified_{tag}.pt")
    torch.save(best_state, ckpt_path)
    model.load_state_dict(best_state)

    ab_norm = evaluate_model(model, va_loader, criterion, device, ablate_mode="normal")
    ab_zero = evaluate_model(model, va_loader, criterion, device, ablate_mode="zero_z")
    ab_nofilm = evaluate_model(model, va_loader, criterion, device, ablate_mode="no_film")
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    print(
        f"  [Best Ep {best_ep}] NormDSC={ab_norm['val_dice']:.4f} | ZeroZDSC={ab_zero['val_dice']:.4f} | "
        f"NoFiLMDSC={ab_nofilm['val_dice']:.4f} | NormAUC={ab_norm['val_auc']:.4f} | ZeroZAUC={ab_zero['val_auc']:.4f} | "
        f"AlphaVec={ab_norm['alpha_vec']}",
        flush=True,
    )

    return {
        "tag": tag,
        "branch_mode": branch_mode,
        "params": n_params,
        "n_qubits": n_qubits,
        "n_layers": n_layers,
        "lambda_seg": lambda_seg,
        "beta_q": beta_q,
        "noise_p": noise_p,
        "best_epoch": best_ep,
        "runtime_s": round(time.time() - t_start, 2),
        "best_normal": ab_norm,
        "best_zero_z": ab_zero,
        "best_no_film": ab_nofilm,
        "ckpt_path": ckpt_path,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True, choices=["step1_surrogates", "exp_bc_modalities", "exp_d_dual_head", "exp_e_resources", "exp_f_noise"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device, dev_name = get_device()
    print(f"=== Q-FUSION UNIFIED SUITE ({args.exp}) | Device: {device} ({dev_name}) | Epochs={args.epochs} ===", flush=True)
    os.makedirs("results", exist_ok=True)
    out_paths = {
        "step1_surrogates": "results/unified_step1_surrogates.json",
        "exp_bc_modalities": "results/unified_exp_bc_modalities.json",
        "exp_d_dual_head": "results/unified_exp_d_dual_head.json",
        "exp_e_resources": "results/unified_exp_e_resources.json",
        "exp_f_noise": "results/unified_exp_f_noise.json",
    }
    out_path = out_paths[args.exp]
    out_summary = {}
    if args.resume and os.path.exists(out_path):
        with open(out_path, "r") as f:
            out_summary = json.load(f)
        print(f"[Resume] Loaded existing {out_path}", flush=True)

    def save_progress():
        with open(out_path, "w") as f:
            json.dump(out_summary, f, indent=2)

    if args.exp == "step1_surrogates":
        tr_ds, va_ds = load_brats_splits(["t1", "t1ce", "t2", "flair"], seed=args.seed)
        modes = ["classical_elem", "classical_rff", "classical_mlp", "fixed_cq", "adaptive_cc_rff", "adaptive_cc_mlp", "adaptive_cq"]
        for mode in modes:
            if mode in out_summary:
                continue
            out_summary[mode] = run_single_config(f"step1_{mode}", mode, tr_ds, va_ds, device, epochs=args.epochs, seed=args.seed, beta_q=0.02)
            save_progress()

    elif args.exp == "exp_bc_modalities":
        tiers = {
            "M2_t1_t2": (["t1", "t2"], False),
            "M3_t1_t2_flair": (["t1", "t2", "flair"], False),
            "M4_all_clean": (["t1", "t1ce", "t2", "flair"], False),
            "M4_all_corrupt": (["t1", "t1ce", "t2", "flair"], True),
        }
        modes = ["classical_rff", "fixed_cq", "adaptive_cc_rff", "adaptive_cq"]
        for t_key, (mods, corrupt) in tiers.items():
            out_summary.setdefault(t_key, {})
            if all(m in out_summary[t_key] for m in modes):
                continue
            tr_ds, va_ds = load_brats_splits(mods, seed=args.seed, corrupt_val=corrupt, corrupt_train=corrupt)
            for mode in modes:
                if mode in out_summary[t_key]:
                    continue
                out_summary[t_key][mode] = run_single_config(f"bc_{t_key}_{mode}", mode, tr_ds, va_ds, device, epochs=args.epochs, seed=args.seed, beta_q=0.02)
                save_progress()

    elif args.exp == "exp_d_dual_head":
        tr_ds, va_ds = load_brats_splits(["t1", "t1ce", "t2", "flair"], seed=args.seed)
        for lam_seg in [0.0, 1.0, 2.0]:
            k = f"lam_{lam_seg}"
            out_summary.setdefault(k, {})
            for mode in ["adaptive_cc_rff", "adaptive_cq"]:
                if mode in out_summary[k]:
                    continue
                out_summary[k][mode] = run_single_config(f"expd_{k}_{mode}", mode, tr_ds, va_ds, device, epochs=args.epochs, seed=args.seed, lambda_seg=lam_seg, beta_q=0.02)
                save_progress()

    elif args.exp == "exp_e_resources":
        tr_ds, va_ds = load_brats_splits(["t1", "t1ce", "t2", "flair"], seed=args.seed)
        budgets = [
            ("4Q_3L_b0.0", 4, 3, 0.0),
            ("8Q_3L_b0.0", 8, 3, 0.0),
            ("8Q_3L_b0.1", 8, 3, 0.1),
            ("8Q_5L_b0.0", 8, 5, 0.0),
            ("12Q_3L_b0.0", 12, 3, 0.0),
        ]
        for b_key, nq, nl, bq in budgets:
            out_summary.setdefault(b_key, {})
            for mode in ["adaptive_cc_rff", "adaptive_cq"]:
                if mode in out_summary[b_key]:
                    continue
                out_summary[b_key][mode] = run_single_config(f"expe_{b_key}_{mode}", mode, tr_ds, va_ds, device, epochs=args.epochs, seed=args.seed, n_qubits=nq, n_layers=nl, beta_q=bq)
                save_progress()

    elif args.exp == "exp_f_noise":
        tr_ds, va_ds = load_brats_splits(["t1", "t1ce", "t2", "flair"], seed=args.seed)
        va_loader = DataLoader(va_ds, batch_size=2, shuffle=False, num_workers=0)
        crit = DualTaskLoss(lambda_seg=1.0).to(device)

        for mode in ["fixed_cq", "adaptive_cc_rff", "adaptive_cq"]:
            k = f"clean_{mode}"
            if k not in out_summary:
                res = run_single_config(f"expf_clean_{mode}", mode, tr_ds, va_ds, device, epochs=args.epochs, seed=args.seed, beta_q=0.02, noise_p=0.0)
                sweep = {}
                if mode in ("fixed_cq", "adaptive_cq"):
                    for p in [0.0, 0.01, 0.03, 0.05]:
                        m_noisy = UnifiedBraTSDualHeadModel(branch_mode=mode, n_qubits=8, n_layers=3, noise_p=p).to(device)
                        m_noisy.load_state_dict(torch.load(res["ckpt_path"], map_location=device))
                        sweep[str(p)] = evaluate_model(m_noisy, va_loader, crit, device)
                res["zero_shot_noise_sweep"] = sweep
                out_summary[k] = res
                save_progress()

        for mode in ["fixed_cq", "adaptive_cq"]:
            k = f"active_p0.03_{mode}"
            if k not in out_summary:
                out_summary[k] = run_single_config(
                    f"expf_active_p0.03_{mode}", mode, tr_ds, va_ds, device, epochs=args.epochs, seed=args.seed, beta_q=0.02, noise_p=0.03
                )
                save_progress()

    save_progress()
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
