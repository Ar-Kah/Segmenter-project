import gc
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Safe for headless / Slurm runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp


# ==========================================
# 1. Config & Paths
# ==========================================
path_to_dataset = "/home/ramo/machine-learning/course-project/student_package_webp/test/images"
test_dir = Path(path_to_dataset)
output_csv = Path("submission.csv")

csv_path = "student_package_webp/train.csv"
img_path = "student_package_webp/train/images"

IMG_SIZE = 1024
BATCH_SIZE = 8        # Fits 16GB V100 at 1024x1024
ACCUM_STEPS = 2       # Effective batch size = 16
NUM_WORKERS = 4
EPOCHS_PER_MODEL = 30 # ~5h per model -> ~10h total overnight for 2 models
VAL_MONITOR_THRESH = 0.25

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch version:", torch.__version__)
print("CUDA version in PyTorch:", torch.version.cuda)
print("Device:", device)


# ==========================================
# 2. Datasets, RLE Helpers & Transforms
# ==========================================
full_df = pd.read_csv(csv_path, dtype={"ID": str})
train_df, val_df = train_test_split(full_df, test_size=0.1, random_state=42)

# --- QUICK SANITY CHECK SUBSET ---
# train_df = train_df.head(64).reset_index(drop=True)
# val_df = val_df.head(16).reset_index(drop=True)
# ---------------------------------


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
        self.df = data if isinstance(data, pd.DataFrame) else pd.read_csv(data, dtype={"ID": str})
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

training_dataset = SegmentationDataset(data=train_df, img_dir=img_path, transform=train_transform)
validation_dataset = SegmentationDataset(data=val_df, img_dir=img_path, transform=val_transform)

train_loader = DataLoader(
    training_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=NUM_WORKERS > 0,
)
val_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=NUM_WORKERS > 0,
)

print(f"Training samples: {len(training_dataset)} | Validation samples: {len(validation_dataset)}")


# ==========================================
# 3. Diverse Model Builders (CNN + Transformer)
# ==========================================
MODEL_CONFIGS = [
    {
        "name": "convnext_base_unetpp",
        "weight": 0.55,
        "checkpoint": Path("model_convnext_base_unetpp.pth"),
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
        "checkpoint": Path("model_mit_b4_fpn.pth"),
        "builder": lambda: smp.FPN(
            encoder_name="mit_b4",
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
        ),
    },
]


# ==========================================
# 4. Loss, Dice & 4-View TTA Prediction
# ==========================================
bce_loss = smp.losses.SoftBCEWithLogitsLoss(smooth_factor=0.05)
lovasz_loss = smp.losses.LovaszLoss(mode="binary", per_image=True, from_logits=True)


def criterion(logits, targets):
    return 0.5 * bce_loss(logits, targets) + 0.5 * lovasz_loss(logits, targets)


def batch_dice(preds_bin, targets, eps=1e-7):
    inter = (preds_bin * targets).sum(dim=(1, 2, 3))
    union = preds_bin.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    return (2.0 * inter + eps) / (union + eps)


def predict_with_tta(model, images):
    """
    4-view Test-Time Augmentation:
      1. Original
      2. Horizontal flip
      3. Vertical flip
      4. 90-degree rotation
    Returns averaged probability map of shape [B, 1, H, W] on CPU.
    """
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        p0 = torch.sigmoid(model(images))

        p_h = torch.sigmoid(model(torch.flip(images, dims=[3])))
        p_h = torch.flip(p_h, dims=[3])

        p_v = torch.sigmoid(model(torch.flip(images, dims=[2])))
        p_v = torch.flip(p_v, dims=[2])

        p_r90 = torch.sigmoid(model(torch.rot90(images, k=1, dims=[2, 3])))
        p_r90 = torch.rot90(p_r90, k=-1, dims=[2, 3])

        probs = 0.25 * (p0 + p_h + p_v + p_r90)
    return probs.float().cpu()


# ==========================================
# 5. Train Each Model Sequentially
# ==========================================
def train_one_model(cfg, epochs=EPOCHS_PER_MODEL):
    gc.collect()
    torch.cuda.empty_cache()

    name = cfg["name"]
    ckpt_path = cfg["checkpoint"]
    print(f"\n{'=' * 60}\nStarting training: {name}\n{'=' * 60}")

    model = cfg["builder"]().to(device)
    with torch.no_grad():
        dummy = torch.randn(2, 3, IMG_SIZE, IMG_SIZE, device=device)
        out = model(dummy)
        assert out.shape == (2, 1, IMG_SIZE, IMG_SIZE), f"Unexpected shape: {out.shape}"
        print(f"[{name}] Forward pass verified: {out.shape}")

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 1e-4},
            {"params": model.decoder.parameters(), "lr": 5e-4},
            {"params": model.segmentation_head.parameters(), "lr": 5e-4},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_dice = 0.0
    history = {"train_loss": [], "val_loss": [], "val_dice": []}

    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        running_train_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, (images, masks) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True).float().unsqueeze(1)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, masks)

            running_train_loss += loss.item()
            scaler.scale(loss / ACCUM_STEPS).backward()

            if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        avg_train_loss = running_train_loss / len(train_loader)

        # Validation (single-view for speed during epochs; full TTA runs after training)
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
                running_val_dice += batch_dice(preds, masks).mean().item()

        avg_val_loss = running_val_loss / len(val_loader)
        avg_val_dice = running_val_dice / len(val_loader)
        scheduler.step()

        elapsed = time.time() - start_time
        print(
            f"[{name}] Epoch [{epoch + 1:02d}/{epochs}] ({elapsed:.1f}s) | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Val Dice: {avg_val_dice:.4f}"
        )

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_dice"].append(avg_val_dice)

        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            torch.save(model.state_dict(), ckpt_path)
            print(f"  --> Saved new best {name} (Val Dice: {best_val_dice:.4f})")

    # Save training curves per model
    epochs_range = range(1, len(history["train_loss"]) + 1)
    best_ep = int(np.argmax(history["val_dice"])) + 1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(epochs_range, history["train_loss"], label="Train Loss", marker="o")
    ax1.plot(epochs_range, history["val_loss"], label="Val Loss", marker="s")
    ax1.set_title(f"{name} - Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss (0.5 SoftBCE + 0.5 Lovasz)")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.plot(epochs_range, history["val_dice"], label="Val Dice", color="green", marker="o")
    ax2.axvline(best_ep, color="red", linestyle="--", label=f"Best ({best_ep}: {best_val_dice:.4f})")
    ax2.set_title(f"{name} - Validation Dice")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Dice")
    ax2.set_ylim(0, 1.0)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(f"training_curves_{name}.png", dpi=150)
    plt.close(fig)

    del model, optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[{name}] Finished! Best single-view Val Dice: {best_val_dice:.4f}")


for cfg in MODEL_CONFIGS:
    train_one_model(cfg)


# ==========================================
# 6. Ensemble + TTA Validation & Threshold Tuning
# ==========================================
print("\n" + "=" * 60)
print("Evaluating Ensemble + 4x TTA on Validation Set & Tuning Threshold")
print("=" * 60)

all_masks = torch.cat([masks.unsqueeze(1).float() for _, masks in val_loader], dim=0)
ensemble_val_probs = torch.zeros_like(all_masks)
total_weight = sum(cfg["weight"] for cfg in MODEL_CONFIGS)

for cfg in MODEL_CONFIGS:
    model = cfg["builder"]().to(device)
    model.load_state_dict(torch.load(cfg["checkpoint"], map_location=device, weights_only=True))
    model.eval()

    model_probs = []
    for images, _ in val_loader:
        images = images.to(device, non_blocking=True)
        model_probs.append(predict_with_tta(model, images))
    model_probs = torch.cat(model_probs, dim=0)

    # Report individual model + TTA score at default 0.25
    ind_dice = batch_dice((model_probs > VAL_MONITOR_THRESH).float(), all_masks).mean().item()
    print(f"Model [{cfg['name']}] + 4x TTA (thresh={VAL_MONITOR_THRESH:.2f}) -> Val Dice: {ind_dice:.4f}")

    ensemble_val_probs += (cfg["weight"] / total_weight) * model_probs

    del model
    gc.collect()
    torch.cuda.empty_cache()

# Fine-grained threshold sweep on Ensemble + TTA probabilities
best_thresh = 0.25
best_ens_dice = -1.0
print("\nThreshold Sweep (Ensemble + 4x TTA):")
for thresh in np.arange(0.10, 0.66, 0.025):
    preds = (ensemble_val_probs > thresh).float()
    dice = batch_dice(preds, all_masks).mean().item()
    print(f"  Threshold {thresh:.3f} -> Ensemble+TTA Val Dice: {dice:.4f}")
    if dice > best_ens_dice:
        best_ens_dice = dice
        best_thresh = float(thresh)

print(f"\n>>> Optimal Threshold: {best_thresh:.3f} | Best Ensemble+TTA Val Dice: {best_ens_dice:.4f} <<<")


# ==========================================
# 7. Test Inference (Ensemble + 4x TTA + Optimal Threshold)
# ==========================================
if test_dir.exists():
    print("\nRunning Test Set Inference with Ensemble + 4x TTA...")
    test_dataset = TestDataset(test_dir, transform=val_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # Load all trained ensemble models for test inference
    loaded_models = []
    for cfg in MODEL_CONFIGS:
        m = cfg["builder"]().to(device)
        m.load_state_dict(torch.load(cfg["checkpoint"], map_location=device, weights_only=True))
        m.eval()
        loaded_models.append((cfg["weight"] / total_weight, m))

    submission_rows = []
    for images, img_ids, orig_hs, orig_ws in test_loader:
        images = images.to(device, non_blocking=True)
        batch_probs = torch.zeros((images.size(0), 1, IMG_SIZE, IMG_SIZE), dtype=torch.float32)

        for w, m in loaded_models:
            batch_probs += w * predict_with_tta(m, images)

        for i in range(images.size(0)):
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
