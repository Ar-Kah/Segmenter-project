#!/usr/bin/env python
# coding: utf-8

# # Training for ML course project

# In[1]:


from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

# TA should only need to change these paths.
path_to_dataset = "/home/ramo/machine-learning/course-project/student_package_webp/test/images"
test_dir = Path(path_to_dataset)
model_path = Path("model_convnext_base_unetpp.pth")
model_name = "tu-convnext_base"
output_csv = Path("submission.csv")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch version:", torch.__version__)
print("CUDA version in PyTorch:", torch.version.cuda)
print("Device:", device)


# ## Dataset
# 
# Make a data set SegmentationDataset class that inherites the Dataset class from torch.utils.data
# This class will do all of the data augmentation operation and convert our RLE arrays into mask matrices together with data augmentation operations and normalization.
# 

# In[2]:


from pathlib import Path
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split

csv_path = "student_package_webp/train.csv"
img_path = "student_package_webp/train/images"

# 1. Force pandas to read the ID column as a string to preserve leading zeros
full_df = pd.read_csv(csv_path, dtype={'ID': str})

train_df, val_df = train_test_split(full_df, test_size=0.1, random_state=42)

# --- QUICK SANITY CHECK SUBSET ---
# Reduce to a tiny fraction for rapid debugging/testing
#train_df = train_df.head(64).reset_index(drop=True)
#val_df = val_df.head(16).reset_index(drop=True)
# ---------------------------------

class SegmentationDataset(Dataset):
    def __init__(self, data, img_dir, transform=None):
        if isinstance(data, pd.DataFrame):
            self.df = data
        else:
            self.df = pd.read_csv(data, dtype={'ID': str})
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
            flat_mask[start_idx:start_idx + length] = 1
        return flat_mask.reshape((height, width), order="F")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # 2. Ensure the ID is always padded to 6 digits with leading zeros
        img_name = str(row['ID']).zfill(6)
        img_path = self.img_dir / f"{img_name}.webp"

        image = np.array(Image.open(img_path).convert("RGB"))
        mask = self.__rle_to_mask(row["annotation"], height=image.shape[0], width=image.shape[1])

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        return image, mask


IMG_SIZE = 1024

train_transform = A.Compose([
    A.Resize(height=IMG_SIZE, width=IMG_SIZE),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.Affine(scale=(0.85, 1.15), translate_percent=(-0.06, 0.06), rotate=(-30, 30), p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    # A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(32, 96), hole_width_range=(32, 96), p=0.3),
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

print(f"Training samples: {len(training_dataset)} | Validation samples: {len(validation_dataset)}")


# In[3]:


import matplotlib.pyplot as plt
import numpy as np
import torch

# Grab one sample from training_dataset
img, mask = training_dataset[0]

# ImageNet mean and std used in your transforms
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])

# Convert tensor from [C, H, W] to [H, W, C] numpy array
img_np = img.permute(1, 2, 0).cpu().numpy()

# Undo normalization: (img * std) + mean
img_np = (img_np * std) + mean
img_np = np.clip(img_np, 0, 1)  # Ensure values stay strictly between 0 and 1

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# Plot the properly restored image
axes[0].imshow(img_np)
axes[0].set_title("Input Image (Restored)")
axes[0].axis("off")

# Plot the mask
mask_np = mask.cpu().numpy() if torch.is_tensor(mask) else mask
axes[1].imshow(mask_np, cmap="gray")
axes[1].set_title(f"Decoded Mask (Pixels: {mask_np.sum()})")
axes[1].axis("off")

plt.tight_layout()
plt.show()


# ## Dataloader
# 
# Instead of using SGD we will use mini batches along side with data shufling.
# 
# These methods will make our training process much more efficient.

# In[4]:


from torch.utils.data import DataLoader

BATCH_SIZE = 8   # Drop to 8 only if using V100 (16GB) at IMG_SIZE=1024
NUM_WORKERS = 4   # Match the CPU cores requested in your Slurm/cluster job

train_loader = DataLoader(
    training_dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=True,       # Shuffle training data every epoch
    num_workers=NUM_WORKERS,      # Load data in parallel
    pin_memory=True,
    persistent_workers=True
)

val_loader = DataLoader(
    validation_dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=False,      # Do not shuffle validation data
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=True
)

print(f"Train batches: {len(train_loader)} | Validation batches: {len(val_loader)}")


# ## Model initialization
# 
# We will initialize our model which will be a pretrained U

# In[5]:


import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

def build_convnext_unetpp(num_classes=1):
    model = smp.UnetPlusPlus(
        encoder_name="tu-convnext_base",
        encoder_weights="imagenet",
        encoder_depth=4,  # ConvNeXt stem has stride 4, so 4 stages total
        decoder_channels=(256, 128, 64, 32),
        decoder_attention_type="scse",  # Spatial + Channel Squeeze & Excitation boosts boundary focus
        in_channels=3,
        classes=num_classes,
    )
    return model

model = build_convnext_unetpp().to(device)

# Quick sanity check before training
with torch.no_grad():
    dummy = torch.randn(2, 3, 1024, 1024, device=device)
    out = model(dummy)
    assert out.shape == (2, 1, 1024, 1024), f"Unexpected output shape: {out.shape}"
    print("Forward pass successful:", out.shape)

# Hybrid Loss: Smoothed BCE + Lovász-Hinge
bce_loss = smp.losses.SoftBCEWithLogitsLoss(smooth_factor=0.05)
lovasz_loss = smp.losses.LovaszLoss(mode="binary", per_image=True, from_logits=True)

def criterion(logits, targets):
    return 0.5 * bce_loss(logits, targets) + 0.5 * lovasz_loss(logits, targets)

# Differential learning rates + ConvNeXt-appropriate weight decay
optimizer = torch.optim.AdamW(
    [
        {"params": model.encoder.parameters(), "lr": 1e-4},
        {"params": model.decoder.parameters(), "lr": 5e-4},
        {"params": model.segmentation_head.parameters(), "lr": 5e-4},
    ],
    weight_decay=1e-2,
)

# Cosine schedule with a 5-epoch linear warmup
EPOCHS = 45
WARMUP_EPOCHS = 5

warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
    optimizer, start_factor=0.1, total_iters=WARMUP_EPOCHS
)
main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-6
)
scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[WARMUP_EPOCHS]
)


# ## Training loop
# 
# Here we will train the model untill we see convergence and before the model starts to overfit to the data.
# 
# Current best outcome with binary cross entropy
# learning rate: 1e-3
# and eta_min 1e-5

# In[6]:


import gc
import time
import torch

gc.collect()
torch.cuda.empty_cache()

print("Training starts!")

ACCUM_STEPS = 2  # BATCH_SIZE=8 * ACCUM_STEPS=2 -> effective batch size of 16
scaler = torch.amp.GradScaler("cuda")
best_val_dice = 0.0
history = {"train_loss": [], "val_loss": [], "val_dice": []}

for epoch in range(EPOCHS):
  start_time = time.time()
  model.train()
  running_train_loss = 0.0
  optimizer.zero_grad(set_to_none=True)

  for step, (images, masks) in enumerate(train_loader):
    images = images.to(device, non_blocking=True)
    masks = masks.to(device, non_blocking=True).float().unsqueeze(1)

    with torch.amp.autocast("cuda", dtype=torch.float16):
      outputs = model(images)
      loss = criterion(outputs, masks)

    running_train_loss += loss.item()
    scaler.scale(loss / ACCUM_STEPS).backward()

    if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
      scaler.step(optimizer)
      scaler.update()
      optimizer.zero_grad(set_to_none=True)

  avg_train_loss = running_train_loss / len(train_loader)

  # --- VALIDATION PHASE ---
  model.eval()
  running_val_loss = 0.0
  running_val_dice = 0.0

  with torch.inference_mode():
    for images, masks in val_loader:
      images = images.to(device, non_blocking=True)
      masks = masks.to(device, non_blocking=True).float().unsqueeze(1)
      with torch.amp.autocast("cuda", dtype=torch.float16):
        outputs = model(images)
        val_loss = criterion(outputs, masks)
      running_val_loss += val_loss.item()

      preds = (torch.sigmoid(outputs) > 0.2).float()
      intersection = (preds * masks).sum(dim=(1, 2, 3))
      union = preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
      dice_score = ((2.0 * intersection + 1e-7) / (union + 1e-7)).mean()
      running_val_dice += dice_score.item()

  avg_val_loss = running_val_loss / len(val_loader)
  avg_val_dice = running_val_dice / len(val_loader)

  scheduler.step()

  elapsed = time.time() - start_time
  print(
      f"Epoch [{epoch + 1:02d}/{EPOCHS}] ({elapsed:.1f}s) | "
      f"Train Loss: {avg_train_loss:.4f} | "
      f"Val Loss: {avg_val_loss:.4f} | "
      f"Val Dice: {avg_val_dice:.4f}"
  )

  history["train_loss"].append(avg_train_loss)
  history["val_loss"].append(avg_val_loss)
  history["val_dice"].append(avg_val_dice)

  if avg_val_dice > best_val_dice:
    best_val_dice = avg_val_dice
    torch.save(model.state_dict(), model_path)
    print(f"  --> Saved new best model (Val Dice: {best_val_dice:.4f})")

print(f"Training complete! Best Val Dice: {best_val_dice:.4f}")


# In[7]:


import matplotlib.pyplot as plt
import numpy as np

epochs = range(1, len(history["train_loss"]) + 1)
best_epoch = int(np.argmax(history["val_dice"])) + 1
best_dice = max(history["val_dice"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# --- Left Plot: Training & Validation Loss ---
ax1.plot(epochs, history["train_loss"], label="Train Loss", marker="o", linewidth=2)
ax1.plot(epochs, history["val_loss"], label="Val Loss", marker="s", linewidth=2)
ax1.set_title("Training & Validation Loss")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss (0.5 BCE + 0.5 Dice)")
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend()

# --- Right Plot: Validation Dice Score ---
ax2.plot(epochs, history["val_dice"], label="Val Dice", color="green", marker="o", linewidth=2)
ax2.axvline(best_epoch, color="red", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch}: {best_dice:.4f})")
ax2.set_title("Validation Dice Score")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Dice Score")
ax2.set_ylim(0, 1.0)
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.legend()

plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)
plt.show()


# In[ ]:


model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
model.eval()

all_probs, all_masks = [], []
with torch.inference_mode():
    for images, masks in val_loader:
        probs = torch.sigmoid(model(images.to(device))).cpu()
        all_probs.append(probs)
        all_masks.append(masks.unsqueeze(1).float())

all_probs = torch.cat(all_probs)
all_masks = torch.cat(all_masks)

for thresh in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60]:
    preds = (all_probs > thresh).float()
    inter = (preds * all_masks).sum(dim=(1, 2, 3))
    union = preds.sum(dim=(1, 2, 3)) + all_masks.sum(dim=(1, 2, 3))
    dice = ((2.0 * inter + 1e-7) / (union + 1e-7)).mean().item()
    print(f"Threshold {thresh:.2f} -> Val Dice: {dice:.4f}")


# In[12]:


import matplotlib.pyplot as plt
import numpy as np

preds = (all_probs > 0.20).float()
inter = (preds * all_masks).sum(dim=(1, 2, 3))
union = preds.sum(dim=(1, 2, 3)) + all_masks.sum(dim=(1, 2, 3))
per_sample_dice = ((2.0 * inter + 1e-7) / (union + 1e-7)).numpy()

# Find 4 worst validation samples
worst_indices = np.argsort(per_sample_dice)[:4]
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])

fig, axes = plt.subplots(4, 3, figsize=(12, 14))
for row, idx in enumerate(worst_indices):
    img, gt = validation_dataset[idx]
    img_np = np.clip((img.permute(1, 2, 0).numpy() * std) + mean, 0, 1)
    pred_np = preds[idx, 0].numpy()

    axes[row, 0].imshow(img_np)
    axes[row, 0].set_title(f"Idx {idx} | GT pixels: {int(gt.sum())}")
    axes[row, 1].imshow(gt.numpy(), cmap="gray")
    axes[row, 1].set_title("Ground Truth")
    axes[row, 2].imshow(pred_np, cmap="gray")
    axes[row, 2].set_title(f"Pred (Dice: {per_sample_dice[idx]:.4f})")
    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout()
plt.show()


# In[ ]:




