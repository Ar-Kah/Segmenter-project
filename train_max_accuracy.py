import gc
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import KFold
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp


# ==========================================
# 1. Config & Paths (Maximum Accuracy + NaN-Safe)
# ==========================================
path_to_dataset = "/home/ramo/machine-learning/course-project/student_package_webp/test/images"
test_dir = Path(path_to_dataset)
output_csv = Path("submission.csv")
ckpt_dir = Path("checkpoints_max_acc")
ckpt_dir.mkdir(parents=True, exist_ok=True)

csv_path = "student_package_webp/train.csv"
img_path = "student_package_webp/train/images"

IMG_SIZE = 1024
BATCH_SIZE = 2                 # Safe on 32GB V100 at 1024x1024
ACCUM_STEPS = 8                # Effective batch size = 16
NUM_WORKERS = 4
N_SPLITS = 5
TARGET_EPOCHS_PER_FOLD = 40
FINETUNE_EPOCHS_ON_CKPT = 15   # Gentle polish epochs when recovering from best weights only (e.g. Fold 1)
VAL_MONITOR_THRESH = 0.30
RESUME_TRAINING = True
EVAL_ONLY = True  # Set True to skip training and run OOF threshold tuning + test inference only

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch version:", torch.__version__)
print("CUDA version in PyTorch:", torch.version.cuda)
print("Device:", device)


# ==========================================
# 2. Datasets, RLE Helpers & Transforms
# ==========================================
full_df = pd.read_csv(csv_path, dtype={"ID": str}).reset_index(drop=True)


def mask_to_rle(mask_bin: np.ndarray) -> str:
    """Convert a binary 2D mask (H, W) into 1-indexed column-major RLE string."""
    pixels = mask_bin.flatten(order="F")
    if pixels.sum() == 0:
        return ""
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)


class SegmentationDataset(Dataset):
    def __init__(self, data, img_dir, transform=None):
        self.df = data.reset_index(drop=True) if isinstance(data, pd.DataFrame) else pd.read_csv(data, dtype={"ID": str})
        self.img_dir = Path(img_dir)
        self.transform = transform

    def __rle_to_mask(self, encoded_input, height, width):
        if pd.isna(encoded_input) or not str(encoded_input).strip():
            return np.zeros((height, width), dtype=np.uint8)
        s = list(map(int, str(encoded_input).split()))
        starts = s[0::2]
        lengths = s[1::2]
        flat_mask = np.zeros(height * width, dtype=np.uint8)
        for start, length in zip(starts, lengths):
            start_idx = start - 1
            flat_mask[start_idx : start_idx + length] = 1
        return flat_mask.reshape((height, width), order="F")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = str(row["ID"]).zfill(6)
        file_path = self.img_dir / f"{img_name}.webp"

        image = np.array(Image.open(file_path).convert("RGB"))
        mask = self.__rle_to_mask(row["annotation"], height=image.shape[0], width=image.shape[1])

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        return image, mask


class TestDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.files = sorted(Path(img_dir).glob("*.webp"))
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        image = np.array(Image.open(file_path).convert("RGB"))
        orig_h, orig_w = image.shape[:2]
        if self.transform:
            image = self.transform(image=image)["image"]
        return image, file_path.stem, orig_h, orig_w


train_transform = A.Compose([
    A.Resize(height=IMG_SIZE, width=IMG_SIZE),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.Affine(scale=(0.85, 1.15), translate_percent=(-0.06, 0.06), rotate=(-30, 30), p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

val_transform = A.Compose([
    A.Resize(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])


# ==========================================
# 3. Diverse Model Families
# ==========================================
MODEL_CONFIGS = [
    {
        "name": "convnext_base_unetpp",
        "weight": 0.55,
        "builder": lambda: smp.UnetPlusPlus(
            encoder_name="tu-convnext_base",
            encoder_weights=True,
            encoder_depth=4,
            decoder_channels=(256, 128, 64, 32),
            decoder_attention_type="scse",
            in_channels=3,
            classes=1,
        ),
    },
    {
        "name": "mit_b4_fpn",
        "weight": 0.45,
        "builder": lambda: smp.FPN(
            encoder_name="mit_b4",
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
        ),
    },
]


# ==========================================
# 4. FP32 Hybrid Loss (BCE + Dice + Lovász), Dice & 8x TTA
# ==========================================
bce_loss = smp.losses.SoftBCEWithLogitsLoss(smooth_factor=0.05)
dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)
lovasz_loss = smp.losses.LovaszLoss(mode="binary", per_image=True, from_logits=True)


def criterion(logits, targets):
    # Force FP32 inside loss calculation so Lovasz/BCE cannot overflow FP16
    with torch.amp.autocast("cuda", enabled=False):
        logits_fp32 = logits.float().clamp(-20.0, 20.0)
        targets_fp32 = targets.float()
        return (
            0.35 * bce_loss(logits_fp32, targets_fp32)
            + 0.35 * dice_loss(logits_fp32, targets_fp32)
            + 0.30 * lovasz_loss(logits_fp32, targets_fp32)
        )


def competition_metric_batch(preds_bin: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Exact competition metric per image: 0.7 * IoU + 0.3 * Recall
    preds_bin, targets: [B, 1, H, W] binary tensors (0 or 1)
    """
    tp = (preds_bin * targets).sum(dim=(1, 2, 3))
    fp = (preds_bin * (1.0 - targets)).sum(dim=(1, 2, 3))
    fn = ((1.0 - preds_bin) * targets).sum(dim=(1, 2, 3))

    pred_empty = (tp + fp) == 0
    targ_empty = (tp + fn) == 0

    both_empty = pred_empty & targ_empty
    one_empty = pred_empty ^ targ_empty

    iou = tp / (tp + fp + fn + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    score = 0.7 * iou + 0.3 * recall

    score = torch.where(both_empty, torch.ones_like(score), score)
    score = torch.where(one_empty, torch.zeros_like(score), score)
    return score


def predict_with_tta_8x(model, images):
    """
    8-view dihedral D4 Test-Time Augmentation:
      4 rotations (k=0, 1, 2, 3) x {original, horizontal flip}.
    Returns averaged probability map [B, 1, H, W] on CPU.
    """
    prob_sum = None
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        for k in range(4):
            rot_in = torch.rot90(images, k=k, dims=[2, 3])
            p_rot = torch.rot90(torch.sigmoid(model(rot_in)), k=-k, dims=[2, 3])

            flip_in = torch.flip(rot_in, dims=[3])
            p_flip = torch.rot90(torch.flip(torch.sigmoid(model(flip_in)), dims=[3]), k=-k, dims=[2, 3])

            view_avg = 0.5 * (p_rot + p_flip)
            prob_sum = view_avg if prob_sum is None else (prob_sum + view_avg)

    return (0.25 * prob_sum).float().cpu()


def plot_curves(history, best_val_dice, title_prefix, save_path):
    if not history["train_loss"]:
        return
    epochs_range = range(1, len(history["train_loss"]) + 1)
    best_ep = int(np.argmax(history["val_dice"])) + 1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(epochs_range, history["train_loss"], label="Train Loss", marker="o")
    ax1.plot(epochs_range, history["val_loss"], label="Val Loss", marker="s")
    ax1.set_title(f"{title_prefix} - Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss (0.35 BCE + 0.35 Dice + 0.30 Lovasz)")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.plot(epochs_range, history["val_dice"], label="Val Dice", color="green", marker="o")
    ax2.axvline(best_ep, color="red", linestyle="--", label=f"Best ({best_ep}: {best_val_dice:.4f})")
    ax2.set_title(f"{title_prefix} - Validation Dice")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Dice")
    ax2.set_ylim(0, 1.0)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


# ==========================================
# 5. Train Fold for a Given Model Config
# ==========================================
def train_fold(cfg, fold_idx, train_ds, val_ds, train_loader, val_loader, target_epochs=TARGET_EPOCHS_PER_FOLD, resume=RESUME_TRAINING):
    gc.collect()
    torch.cuda.empty_cache()

    tag = f"{cfg['name']}_fold{fold_idx}"
    ckpt_path = ckpt_dir / f"model_{tag}.pth"
    resume_path = ckpt_dir / f"resume_{tag}.pth"
    curve_path = ckpt_dir / f"curves_{tag}.png"

    print(f"\n{'=' * 65}\n[{tag}] Train: {len(train_ds)} | Val: {len(val_ds)}\n{'=' * 65}")

    model = cfg["builder"]().to(device)
    if fold_idx == 0:
        with torch.no_grad():
            dummy = torch.randn(2, 3, IMG_SIZE, IMG_SIZE, device=device)
            out = model(dummy)
            assert out.shape == (2, 1, IMG_SIZE, IMG_SIZE), f"Unexpected shape: {out.shape}"
            print(f"[{tag}] Forward pass verified: {out.shape}")

    lr_scale = 1.0
    effective_target_epochs = target_epochs
    start_epoch = 0
    best_val_dice = 0.0
    history = {"train_loss": [], "val_loss": [], "val_dice": []}

    # Check if we are recovering from best-weights only (e.g. Fold 1 after deleting corrupted resume_path)
    recovering_from_best_only = resume and (not resume_path.exists()) and ckpt_path.exists()
    if recovering_from_best_only:
        lr_scale = 0.25
        effective_target_epochs = FINETUNE_EPOCHS_ON_CKPT

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 1e-4 * lr_scale},
            {"params": model.decoder.parameters(), "lr": 3e-4 * lr_scale},
            {"params": model.segmentation_head.parameters(), "lr": 3e-4 * lr_scale},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=effective_target_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    if resume and resume_path.exists():
        state = torch.load(resume_path, map_location=device, weights_only=False)
        effective_target_epochs = int(state.get("target_epochs", target_epochs))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=effective_target_epochs, eta_min=1e-6)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        if "scaler_state_dict" in state:
            scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch = int(state.get("epoch", 0))
        best_val_dice = float(state.get("best_val_dice", 0.0))
        history = state.get("history", history)
        print(f"[{tag}] Resumed from {resume_path} at epoch {start_epoch}/{effective_target_epochs} (best Dice: {best_val_dice:.4f})")
    elif recovering_from_best_only:
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.eval()
        baseline_dice = 0.0
        with torch.inference_mode():
            for b_imgs, b_masks in val_loader:
                b_imgs = b_imgs.to(device, non_blocking=True)
                b_masks = b_masks.to(device, non_blocking=True).float().unsqueeze(1)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    b_out = model(b_imgs)
                b_preds = (torch.sigmoid(b_out) > VAL_MONITOR_THRESH).float()
                baseline_dice += competition_metric_batch(b_preds, b_masks).mean().item()
        best_val_dice = baseline_dice / len(val_loader)
        del b_imgs, b_masks, b_out, b_preds
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[{tag}] Recovered weights from {ckpt_path} (verified Val Dice: {best_val_dice:.4f}). "
            f"Running {effective_target_epochs} gentle polish epochs at 0.25x LR..."
        )

    if start_epoch >= effective_target_epochs:
        print(f"[{tag}] Already completed ({start_epoch}/{effective_target_epochs} epochs); skipping.")
        del model, optimizer, scheduler, scaler
        gc.collect()
        torch.cuda.empty_cache()
        return ckpt_path, best_val_dice

    for epoch in range(start_epoch, effective_target_epochs):
        start_time = time.time()
        model.train()
        running_train_loss = 0.0
        nan_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (images, masks) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True).float().unsqueeze(1)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, masks)

            if not torch.isfinite(loss):
                nan_batches += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            running_train_loss += loss.item()
            scaler.scale(loss / ACCUM_STEPS).backward()

            if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        if nan_batches > 0:
            print(f"  [Warning] Skipped {nan_batches} non-finite batches in epoch {epoch + 1}")
        avg_train_loss = running_train_loss / max(1, (len(train_loader) - nan_batches))

        model.eval()
        running_val_loss = 0.0
        running_val_dice = 0.0

        with torch.inference_mode():
            for images, masks in val_loader:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True).float().unsqueeze(1)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    outputs = model(images)
                    val_loss = criterion(outputs, masks)
                running_val_loss += val_loss.item()

                preds = (torch.sigmoid(outputs) > VAL_MONITOR_THRESH).float()
                running_val_dice += competition_metric_batch(preds, masks).mean().item()

        avg_val_loss = running_val_loss / len(val_loader)
        avg_val_dice = running_val_dice / len(val_loader)
        scheduler.step()

        del images, masks, outputs, loss, val_loss, preds
        gc.collect()
        torch.cuda.empty_cache()

        elapsed = time.time() - start_time
        print(
            f"[{tag}] Epoch [{epoch + 1:02d}/{effective_target_epochs}] ({elapsed:.1f}s) | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Val Dice: {avg_val_dice:.4f}"
        )

        if not (np.isfinite(avg_train_loss) and np.isfinite(avg_val_loss)):
            print(f"  [Error] Non-finite epoch loss detected in {tag}; stopping fold early to preserve best checkpoint.")
            break

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_dice"].append(avg_val_dice)

        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            torch.save(model.state_dict(), ckpt_path)
            print(f"  --> Saved new best {tag} (Val Dice: {best_val_dice:.4f})")

        torch.save(
            {
                "epoch": epoch + 1,
                "target_epochs": effective_target_epochs,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_dice": best_val_dice,
                "history": history,
            },
            resume_path,
        )

    plot_curves(history, best_val_dice, tag, curve_path)

    del model, optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return ckpt_path, best_val_dice


# ==========================================
# 6. Build Folds & Train All Models
# ==========================================
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
folds = list(kf.split(full_df))
trained_checkpoints = []

for cfg in MODEL_CONFIGS:
    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        tag = f"{cfg['name']}_fold{fold_idx}"
        ckpt_path = ckpt_dir / f"model_{tag}.pth"

        if not EVAL_ONLY:
            train_ds = SegmentationDataset(full_df.iloc[train_idx], img_path, transform=train_transform)
            val_ds = SegmentationDataset(full_df.iloc[val_idx], img_path, transform=val_transform)

            train_loader = DataLoader(
                train_ds,
                batch_size=BATCH_SIZE,
                shuffle=True,
                num_workers=NUM_WORKERS,
                pin_memory=True,
                persistent_workers=NUM_WORKERS > 0,
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=NUM_WORKERS,
                pin_memory=True,
                persistent_workers=NUM_WORKERS > 0,
            )
            ckpt_path, _ = train_fold(cfg, fold_idx, train_ds, val_ds, train_loader, val_loader)

        trained_checkpoints.append({
            "model_name": cfg["name"],
            "weight": cfg["weight"],
            "builder": cfg["builder"],
            "fold_idx": fold_idx,
            "val_idx": val_idx,
            "checkpoint": ckpt_path,
        })

# ==========================================
# 7. Memory-Safe Out-of-Fold 8x TTA & Threshold Tuning
# ==========================================
print("\n" + "=" * 65)
print("Computing Out-of-Fold (OOF) Predictions with 8x TTA & Tuning Threshold")
print("=" * 65)

thresholds = np.arange(0.15, 0.70, 0.025)
thresh_scores = {float(t): [] for t in thresholds}

for fold_idx, (_, val_idx) in enumerate(folds):
    fold_items = [
        item for item in trained_checkpoints
        if item["fold_idx"] == fold_idx and item["checkpoint"].exists()
    ]
    if not fold_items:
        continue

    print(f"[Fold {fold_idx}/{N_SPLITS - 1}] Evaluating {len(val_idx)} val images across {len(fold_items)} models...")
    val_ds = SegmentationDataset(full_df.iloc[val_idx], img_path, transform=val_transform)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=NUM_WORKERS)

    # Store only ONE fold in float16 (~2 GB RAM instead of 40 GB)
    fold_probs = torch.zeros((len(val_idx), 1, IMG_SIZE, IMG_SIZE), dtype=torch.float16)
    fold_weight_sum = sum(item["weight"] for item in fold_items)

    for item in fold_items:
        model = item["builder"]().to(device)
        model.load_state_dict(torch.load(item["checkpoint"], map_location=device, weights_only=True))
        model.eval()

        ptr = 0
        for images, _ in val_loader:
            bsz = images.size(0)
            images = images.to(device, non_blocking=True)
            probs = predict_with_tta_8x(model, images).half()
            fold_probs[ptr : ptr + bsz] += (item["weight"] / fold_weight_sum) * probs
            ptr += bsz

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Load targets for this fold only
    fold_targets = torch.stack(
        [val_ds[i][1].unsqueeze(0).float() for i in range(len(val_ds))],
        dim=0,
    )

    for thresh in thresholds:
        preds = (fold_probs > thresh).float()
        scores = competition_metric_batch(preds, fold_targets)
        thresh_scores[float(thresh)].append(scores.mean().item())

    del fold_probs, fold_targets
    gc.collect()

best_thresh = 0.30
best_oof_score = -1.0
print("\nThreshold Sweep (OOF Ensemble + 8x TTA, Competition Metric):")
for thresh in thresholds:
    t_key = float(thresh)
    if not thresh_scores[t_key]:
        continue
    mean_score = float(np.mean(thresh_scores[t_key]))
    print(f"  Threshold {t_key:.3f} -> OOF Score: {mean_score:.4f}")
    if mean_score > best_oof_score:
        best_oof_score = mean_score
        best_thresh = t_key

print(f"\n>>> Optimal Threshold: {best_thresh:.3f} | Best OOF Score: {best_oof_score:.4f} <<<")


# ==========================================
# 8. Test Inference (All Fold Models + 8x TTA + Optimal Threshold)
# ==========================================
if test_dir.exists():
    print("\nRunning Test Set Inference across All Trained Fold Models with 8x TTA...")
    test_dataset = TestDataset(test_dir, transform=val_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    all_test_probs = None
    total_ckpt_weight = 0.0

    for item in trained_checkpoints:
        if not item["checkpoint"].exists():
            continue
        m = item["builder"]().to(device)
        m.load_state_dict(torch.load(item["checkpoint"], map_location=device, weights_only=True))
        m.eval()

        model_test_probs = []
        for images, _, _, _ in test_loader:
            images = images.to(device, non_blocking=True)
            model_test_probs.append(predict_with_tta_8x(m, images))
        model_test_probs = torch.cat(model_test_probs, dim=0)

        w = item["weight"]
        all_test_probs = (w * model_test_probs) if all_test_probs is None else (all_test_probs + w * model_test_probs)
        total_ckpt_weight += w

        del m, model_test_probs
        gc.collect()
        torch.cuda.empty_cache()

    if all_test_probs is not None and total_ckpt_weight > 0:
        all_test_probs /= total_ckpt_weight

        submission_rows = []
        idx_ptr = 0
        for _, img_ids, orig_hs, orig_ws in test_loader:
            bsz = len(img_ids)
            batch_probs = all_test_probs[idx_ptr : idx_ptr + bsz]
            idx_ptr += bsz

            for i in range(bsz):
                orig_h = int(orig_hs[i])
                orig_w = int(orig_ws[i])
                prob_map = batch_probs[i : i + 1]
                if (orig_h, orig_w) != (IMG_SIZE, IMG_SIZE):
                    prob_map = torch.nn.functional.interpolate(
                        prob_map, size=(orig_h, orig_w), mode="bilinear", align_corners=False
                    )
                pred_mask = (prob_map[0, 0].numpy() > best_thresh).astype(np.uint8)
                rle = mask_to_rle(pred_mask)
                submission_rows.append({"ID": img_ids[i], "annotation": rle})

        sub_df = pd.DataFrame(submission_rows)
        sub_df.to_csv(output_csv, index=False)
        print(f"Saved {output_csv} with {len(sub_df)} predictions using threshold={best_thresh:.3f}!")
else:
    print(f"\nTest directory not found at {test_dir}; skipping test inference.")
