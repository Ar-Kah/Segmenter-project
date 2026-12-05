import copy
import gc
import math
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import segmentation_models_pytorch as smp
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ==========================================
# 1. Configuration & Paths
# ==========================================
DATA_ROOT = Path("student_package_webp")
TRAIN_CSV = DATA_ROOT / "train.csv"
TRAIN_IMG_DIR = DATA_ROOT / "train" / "images"
TEST_IMG_DIR = Path("/home/ramo/machine-learning/course-project/student_package_webp/test/images")

CKPT_DIR = Path("checkpoints_trufor_forensic")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_CSV = Path("submission_trufor_forensic.csv")

IMG_SIZE = 1024
BATCH_SIZE = 2                 # Safe on 32GB V100 at 1024x1024
ACCUM_STEPS = 8                # Effective batch size = 16
NUM_WORKERS = 4
N_SPLITS = 5
EPOCHS_PER_FOLD = 35
WARMUP_EPOCHS = 3
EMA_DECAY = 0.999
RESUME_TRAINING = True
EVAL_ONLY = False              # Set True to skip training and only run OOF tuning + test inference

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | Device: {device}")


# ==========================================
# 2. Exact Competition Metric & RLE Helpers
# ==========================================
def competition_metric_batch(preds_bin: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Exact competition metric per image:
      Score = 0.7 * IoU + 0.3 * Recall
    Edge cases:
      - Both predicted & target masks empty -> 1.0
      - Exactly one mask empty -> 0.0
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


def mask_to_rle(mask: np.ndarray) -> str:
    """1-based, column-major (order='F') RLE encoder matching competition specification."""
    mask = np.asarray(mask, dtype=np.uint8)
    pixels = mask.ravel(order="F")
    if pixels.sum() == 0:
        return ""
    padded = np.pad(pixels, (1, 1), constant_values=0)
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts = changes[::2] + 1
    lengths = changes[1::2] - changes[::2]
    return " ".join(str(v) for pair in zip(starts, lengths) for v in pair)


def rle_to_mask(encoded_input, height: int, width: int) -> np.ndarray:
    if pd.isna(encoded_input) or not str(encoded_input).strip():
        return np.zeros((height, width), dtype=np.uint8)
    s = list(map(int, str(encoded_input).split()))
    starts = s[0::2]
    lengths = s[1::2]
    flat_mask = np.zeros(height * width, dtype=np.uint8)
    for start, length in zip(starts, lengths):
        flat_mask[start - 1 : start - 1 + length] = 1
    return flat_mask.reshape((height, width), order="F")


def filter_small_components(mask_bin: np.ndarray, min_pixels: int) -> np.ndarray:
    """Remove tiny isolated false-positive speckles so unedited images score 1.0."""
    if min_pixels <= 0 or mask_bin.sum() == 0:
        return mask_bin
    if mask_bin.sum() < min_pixels:
        return np.zeros_like(mask_bin)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bin.astype(np.uint8), connectivity=8)
    cleaned = np.zeros_like(mask_bin, dtype=np.uint8)
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] >= min_pixels:
            cleaned[labels == label_id] = 1
    return cleaned


# ==========================================
# 3. Forensic Noise Extraction Layers (SRM + Bayar + FFT)
# ==========================================
def build_srm_kernels() -> torch.Tensor:
    """
    Constructs 30 classic Steganalysis Rich Model (SRM) 5x5 high-pass filter kernels
    (applied across 3 RGB channels -> 90->30 group/1x1 projection) to expose
    camera/AI generation noise residuals invisible in RGB.
    """
    filter1 = np.array([[0, 0, 0, 0, 0],
                        [0, -1, 2, -1, 0],
                        [0, 2, -4, 2, 0],
                        [0, -1, 2, -1, 0],
                        [0, 0, 0, 0, 0]], dtype=np.float32) / 4.0

    filter2 = np.array([[-1, 2, -2, 2, -1],
                        [2, -6, 8, -6, 2],
                        [-2, 8, -12, 8, -2],
                        [2, -6, 8, -6, 2],
                        [-1, 2, -2, 2, -1]], dtype=np.float32) / 12.0

    filter3 = np.array([[0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 1, -2, 1, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0]], dtype=np.float32) / 2.0

    # Add directional 1st, 2nd, 3rd order edge/spam filters for 10 distinct high-pass kernels
    f_vert = filter3.T
    f_diag1 = np.zeros((5, 5), dtype=np.float32)
    f_diag1[1, 1], f_diag1[2, 2], f_diag1[3, 3] = 0.5, -1.0, 0.5
    f_diag2 = np.fliplr(f_diag1).copy()

    f_3rd_h = np.array([[0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                        [-1, 3, -3, 1, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0]], dtype=np.float32) / 3.0
    f_3rd_v = f_3rd_h.T

    f_lap = np.array([[0, 0, -1, 0, 0],
                      [0, 0, 2, 0, 0],
                      [-1, 2, -4, 2, -1],
                      [0, 0, 2, 0, 0],
                      [0, 0, -1, 0, 0]], dtype=np.float32) / 4.0

    f_square3 = np.array([[0, 0, 0, 0, 0],
                          [0, -1, 2, -1, 0],
                          [0, 2, -4, 2, 0],
                          [0, -1, 2, -1, 0],
                          [0, 0, 0, 0, 0]], dtype=np.float32) / 4.0

    base_filters = [filter1, filter2, filter3, f_vert, f_diag1, f_diag2, f_3rd_h, f_3rd_v, f_lap, f_square3]
    kernels = []
    for k in base_filters:
        for ch in range(3):
            w = np.zeros((3, 5, 5), dtype=np.float32)
            w[ch] = k
            kernels.append(w)
    return torch.from_numpy(np.stack(kernels, axis=0))  # [30, 3, 5, 5]


class BayarConv2d(nn.Module):
    """
    Constrained forensic convolution (Bayar & Stamm): forces center weight = -1
    and surrounding weights to sum to +1 at every forward pass so the filter
    suppresses image content and learns pure prediction-error noise residuals.
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 6, kernel_size: int = 5):
        super().__init__()
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.05)
        mask = torch.ones((out_channels, in_channels, kernel_size, kernel_size))
        mask[:, :, self.pad, self.pad] = 0.0
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight * self.mask
        w_sum = w.sum(dim=(2, 3), keepdim=True) + 1e-7
        w = w / w_sum
        w[:, :, self.pad, self.pad] = -1.0
        return F.conv2d(x, w, padding=self.pad)


class ForensicNoiseExtractor(nn.Module):
    """
    Extracts a 3-channel learned forensic fingerprint map (analogous to TruFor's Noiseprint++)
    combining:
      1. Fixed 30-filter SRM high-pass residuals (clamped with HardTanh)
      2. Learnable 6-filter Bayar constrained residual convolutions
      3. High-frequency spatial gradient / Laplacian energy
    """
    def __init__(self):
        super().__init__()
        srm_w = build_srm_kernels()
        self.srm_conv = nn.Conv2d(3, 30, kernel_size=5, padding=2, bias=False)
        self.srm_conv.weight = nn.Parameter(srm_w, requires_grad=False)
        self.bayar_conv = BayarConv2d(in_channels=3, out_channels=6, kernel_size=5)

        self.proj = nn.Sequential(
            nn.Conv2d(36, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(3),
        )

    def forward(self, x_raw_01: torch.Tensor) -> torch.Tensor:
        # Operate in FP32 on [0, 1] pixel range to preserve subtle sub-pixel forensic noise
        with torch.amp.autocast("cuda", enabled=False):
            x = x_raw_01.float()
            srm_feat = torch.clamp(self.srm_conv(x), -3.0, 3.0)
            bayar_feat = torch.clamp(self.bayar_conv(x), -3.0, 3.0)
            combined = torch.cat([srm_feat, bayar_feat], dim=1)
            return self.proj(combined)


# ==========================================
# 4. Cross-Modal Feature Rectification & Fusion (TruFor / CMX Style)
# ==========================================
class CrossModalFusionBlock(nn.Module):
    """
    Reweights RGB features and Forensic Noise features using channel + spatial
    cross-attention, then fuses them into a unified multi-scale representation.
    """
    def __init__(self, c_rgb: int, c_noise: int, c_out: int):
        super().__init__()
        self.proj_rgb = nn.Sequential(
            nn.Conv2d(c_rgb, c_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.GELU(),
        )
        self.proj_noise = nn.Sequential(
            nn.Conv2d(c_noise, c_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.GELU(),
        )

        # Channel gate
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_out * 2, c_out // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(c_out // 2, c_out * 2, kernel_size=1),
            nn.Sigmoid(),
        )

        # Spatial gate
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(c_out * 2, 2, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

        self.fuse_conv = nn.Sequential(
            nn.Conv2d(c_out * 2, c_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.GELU(),
        )

    def forward(self, f_rgb: torch.Tensor, f_noise: torch.Tensor) -> torch.Tensor:
        r = self.proj_rgb(f_rgb)
        n = self.proj_noise(f_noise)
        if n.shape[-2:] != r.shape[-2:]:
            n = F.interpolate(n, size=r.shape[-2:], mode="bilinear", align_corners=False)

        cat = torch.cat([r, n], dim=1)
        ch_w = self.channel_gate(cat)
        w_r_ch, w_n_ch = torch.chunk(ch_w, 2, dim=1)

        sp_w = self.spatial_gate(cat)
        w_r_sp, w_n_sp = sp_w[:, 0:1], sp_w[:, 1:2]

        r_rect = r * w_r_ch * w_r_sp + r
        n_rect = n * w_n_ch * w_n_sp + n
        return self.fuse_conv(torch.cat([r_rect, n_rect], dim=1))


class TruForDualStreamNet(nn.Module):
    """
    TruFor-inspired Dual-Stream Forensic Localization Network:
      - RGB Stream: SegFormer MiT-B4 encoder
      - Forensic Stream: Learned Noiseprint Extractor -> SegFormer MiT-B1 encoder
      - Multi-Scale Cross-Modal Fusion (4 pyramid stages)
      - FPN + scSE Decoder + Segmentation Head + Auxiliary Global Tamper Presence Head
    """
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights_arg = "imagenet" if pretrained else None

        self.noise_extractor = ForensicNoiseExtractor()

        # Dual SegFormer backbones (matching TruFor's CMX architecture)
        self.rgb_encoder = smp.encoders.get_encoder(
            "mit_b4", in_channels=3, depth=5, weights=weights_arg
        )
        self.noise_encoder = smp.encoders.get_encoder(
            "mit_b1", in_channels=3, depth=5, weights=weights_arg
        )

        # MiT-B4 channels: (3, 0, 64, 128, 320, 512)
        # MiT-B1 channels: (3, 0, 64, 128, 320, 512)
        rgb_ch = self.rgb_encoder.out_channels
        noise_ch = self.noise_encoder.out_channels

        self.fusion_s2 = CrossModalFusionBlock(rgb_ch[2], noise_ch[2], 64)
        self.fusion_s3 = CrossModalFusionBlock(rgb_ch[3], noise_ch[3], 128)
        self.fusion_s4 = CrossModalFusionBlock(rgb_ch[4], noise_ch[4], 320)
        self.fusion_s5 = CrossModalFusionBlock(rgb_ch[5], noise_ch[5], 512)

        # Lightweight FPN Decoder with scSE spatial-channel attention
        self.p5 = nn.Conv2d(512, 256, kernel_size=1)
        self.p4 = nn.Conv2d(320, 256, kernel_size=1)
        self.p3 = nn.Conv2d(128, 256, kernel_size=1)
        self.p2 = nn.Conv2d(64, 256, kernel_size=1)

        self.smooth4 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU())
        self.smooth3 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU())
        self.smooth2 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU())
        self.smooth5 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.GELU())

        self.seg_head = nn.Sequential(
            nn.Conv2d(512, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(128, 1, kernel_size=1),
        )

        # Auxiliary image-level tamper classifier (suppresses false positives on authentic images)
        self.tamper_cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x_raw_01: torch.Tensor):
        # 1. Extract forensic noiseprint map directly from un-normalized [0, 1] image
        noise_map = self.noise_extractor(x_raw_01)

        # 2. Standard ImageNet normalization for RGB stream
        x_norm = (x_raw_01 - self.mean) / self.std

        rgb_feats = self.rgb_encoder(x_norm)
        noise_feats = self.noise_encoder(noise_map)

        f2 = self.fusion_s2(rgb_feats[2], noise_feats[2])  # H/4
        f3 = self.fusion_s3(rgb_feats[3], noise_feats[3])  # H/8
        f4 = self.fusion_s4(rgb_feats[4], noise_feats[4])  # H/16
        f5 = self.fusion_s5(rgb_feats[5], noise_feats[5])  # H/32

        # Top-down FPN
        m5 = self.p5(f5)
        m4 = self.p4(f4) + F.interpolate(m5, size=f4.shape[-2:], mode="bilinear", align_corners=False)
        m3 = self.p3(f3) + F.interpolate(m4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        m2 = self.p2(f2) + F.interpolate(m3, size=f2.shape[-2:], mode="bilinear", align_corners=False)

        target_hw = f2.shape[-2:]
        d5 = F.interpolate(self.smooth5(m5), size=target_hw, mode="bilinear", align_corners=False)
        d4 = F.interpolate(self.smooth4(m4), size=target_hw, mode="bilinear", align_corners=False)
        d3 = F.interpolate(self.smooth3(m3), size=target_hw, mode="bilinear", align_corners=False)
        d2 = self.smooth2(m2)

        fused_pyramid = torch.cat([d2, d3, d4, d5], dim=1)  # [B, 512, H/4, W/4]
        logits = F.interpolate(self.seg_head(fused_pyramid), size=x_raw_01.shape[-2:], mode="bilinear", align_corners=False)
        cls_logit = self.tamper_cls_head(f5).squeeze(-1)   # [B]
        return logits, cls_logit


# ==========================================
# 5. Metric-Aligned Loss (0.7 IoU + 0.3 Recall + Empty-Mask Protection)
# ==========================================
lovasz_loss_fn = smp.losses.LovaszLoss(mode="binary", per_image=True, from_logits=True)
tversky_loss_fn = smp.losses.TverskyLoss(mode="binary", from_logits=True, alpha=0.30, beta=0.70, smooth=1.0)


def forensic_metric_loss(logits: torch.Tensor, cls_logit: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Aligned directly to Score = 0.7 * IoU + 0.3 * Recall:
      - Soft per-image IoU loss (weight 0.40)
      - Recall-biased Tversky loss (alpha=0.30 FP, beta=0.70 FN; weight 0.30)
      - Lovasz-Hinge loss for crisp boundary IoU (weight 0.25)
      - Empty-image false-positive penalty + image-level tamper BCE (weight 0.05)
    """
    with torch.amp.autocast("cuda", enabled=False):
        logits_fp32 = logits.float().clamp(-20.0, 20.0)
        targets_fp32 = targets.float()
        probs = torch.sigmoid(logits_fp32)

        # Per-image Soft IoU loss
        inter = (probs * targets_fp32).sum(dim=(1, 2, 3))
        union = (probs + targets_fp32 - probs * targets_fp32).sum(dim=(1, 2, 3))
        soft_iou = (inter + 1.0) / (union + 1.0)
        loss_iou = (1.0 - soft_iou).mean()

        # Recall-weighted Tversky & Lovasz
        loss_tversky = tversky_loss_fn(logits_fp32, targets_fp32)
        loss_lovasz = lovasz_loss_fn(logits_fp32, targets_fp32)

        # Explicit penalty for activating pixels on completely empty (unedited) images
        is_empty = (targets_fp32.sum(dim=(1, 2, 3)) == 0).float()
        empty_fp_energy = (probs.mean(dim=(1, 2, 3)) * is_empty).mean()

        # Image-level presence BCE
        has_tamper = 1.0 - is_empty
        loss_cls = F.binary_cross_entropy_with_logits(cls_logit.float(), has_tamper)

        return (
            0.40 * loss_iou
            + 0.30 * loss_tversky
            + 0.25 * loss_lovasz
            + 0.05 * loss_cls
            + 0.50 * empty_fp_energy
        )


# ==========================================
# 6. Datasets & Forensic-Safe Augmentations
# ==========================================
class ForensicSegDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: Path, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_name = str(row["ID"]).zfill(6)
        file_path = self.img_dir / f"{img_name}.webp"

        image = np.array(Image.open(file_path).convert("RGB"))
        mask = rle_to_mask(row["annotation"], height=image.shape[0], width=image.shape[1])

        if self.transform is not None:
            aug = self.transform(image=image, mask=mask)
            image = aug["image"]
            mask = aug["mask"]

        # Convert uint8 [0..255] tensor to float32 [0.0..1.0] (preserving forensic noise)
        image = image.float() / 255.0
        return image, mask


class ForensicTestDataset(Dataset):
    def __init__(self, img_dir: Path, transform=None):
        extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
        self.files = sorted(p for p in Path(img_dir).iterdir() if p.is_file() and p.suffix.lower() in extensions)
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int):
        file_path = self.files[idx]
        image = np.array(Image.open(file_path).convert("RGB"))
        orig_h, orig_w = image.shape[:2]
        if self.transform is not None:
            image = self.transform(image=image)["image"]
        image = image.float() / 255.0
        return image, file_path.stem, orig_h, orig_w


# Geometry-only augmentations: preserves pixel-level forensic noise residuals!
train_transform = A.Compose([
    A.Resize(height=IMG_SIZE, width=IMG_SIZE, interpolation=cv2.INTER_LINEAR),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    ToTensorV2(),
])

val_transform = A.Compose([
    A.Resize(height=IMG_SIZE, width=IMG_SIZE, interpolation=cv2.INTER_LINEAR),
    ToTensorV2(),
])


# ==========================================
# 7. EMA Helper & 8x Dihedral TTA
# ==========================================
class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.copy_(v * self.decay + msd[k].detach() * (1.0 - self.decay))
            else:
                v.copy_(msd[k])


def predict_tta_8x(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """8-view dihedral D4 TTA returning averaged probability map [B, 1, H, W] on CPU."""
    prob_sum = None
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        for k in range(4):
            rot_in = torch.rot90(images, k=k, dims=[2, 3])
            logits_rot, cls_rot = model(rot_in)
            # Gate pixel probabilities softly by global tamper probability
            gate_rot = torch.sigmoid(cls_rot).view(-1, 1, 1, 1).clamp(min=0.15)
            p_rot = torch.rot90(torch.sigmoid(logits_rot) * gate_rot, k=-k, dims=[2, 3])

            flip_in = torch.flip(rot_in, dims=[3])
            logits_flip, cls_flip = model(flip_in)
            gate_flip = torch.sigmoid(cls_flip).view(-1, 1, 1, 1).clamp(min=0.15)
            p_flip = torch.rot90(torch.flip(torch.sigmoid(logits_flip) * gate_flip, dims=[3]), k=-k, dims=[2, 3])

            view_avg = 0.5 * (p_rot + p_flip)
            prob_sum = view_avg if prob_sum is None else (prob_sum + view_avg)

    return (0.25 * prob_sum).float().cpu()


# ==========================================
# 8. Stratified Fold Split (Stratified by Empty vs. Tampered Mask)
# ==========================================
full_df = pd.read_csv(TRAIN_CSV, dtype={"ID": str}).reset_index(drop=True)
full_df["has_mask"] = (~full_df["annotation"].isna() & (full_df["annotation"].astype(str).str.strip() != "")).astype(int)
print(f"Dataset loaded: {len(full_df)} images | Tampered: {full_df['has_mask'].sum()} | Empty: {(1 - full_df['has_mask']).sum()}")

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
folds = list(skf.split(full_df, full_df["has_mask"]))


# ==========================================
# 9. Fold Training Loop (Optimizing Exact Competition Metric)
# ==========================================
def train_fold(fold_idx: int, train_idx: np.ndarray, val_idx: np.ndarray) -> Path:
    gc.collect()
    torch.cuda.empty_cache()

    ckpt_path = CKPT_DIR / f"trufor_forensic_fold{fold_idx}.pth"
    resume_path = CKPT_DIR / f"resume_trufor_fold{fold_idx}.pth"

    if EVAL_ONLY:
        return ckpt_path

    train_ds = ForensicSegDataset(full_df.iloc[train_idx], TRAIN_IMG_DIR, transform=train_transform)
    val_ds = ForensicSegDataset(full_df.iloc[val_idx], TRAIN_IMG_DIR, transform=val_transform)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=NUM_WORKERS > 0
    )
    val_loader = DataLoader(
        val_ds, batch_size=4, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=NUM_WORKERS > 0
    )

    print(f"\n{'=' * 70}\n[TruFor-Forensic Fold {fold_idx}] Train: {len(train_ds)} | Val: {len(val_ds)}\n{'=' * 70}")

    model = TruForDualStreamNet(pretrained=True).to(device)
    ema_helper = ModelEMA(model, decay=EMA_DECAY)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.noise_extractor.parameters(), "lr": 3e-4},
            {"params": model.rgb_encoder.parameters(), "lr": 8e-5},
            {"params": model.noise_encoder.parameters(), "lr": 1.5e-4},
            {"params": model.fusion_s2.parameters(), "lr": 2.5e-4},
            {"params": model.fusion_s3.parameters(), "lr": 2.5e-4},
            {"params": model.fusion_s4.parameters(), "lr": 2.5e-4},
            {"params": model.fusion_s5.parameters(), "lr": 2.5e-4},
            {"params": model.p2.parameters(), "lr": 2.5e-4},
            {"params": model.p3.parameters(), "lr": 2.5e-4},
            {"params": model.p4.parameters(), "lr": 2.5e-4},
            {"params": model.p5.parameters(), "lr": 2.5e-4},
            {"params": model.smooth2.parameters(), "lr": 2.5e-4},
            {"params": model.smooth3.parameters(), "lr": 2.5e-4},
            {"params": model.smooth4.parameters(), "lr": 2.5e-4},
            {"params": model.smooth5.parameters(), "lr": 2.5e-4},
            {"params": model.seg_head.parameters(), "lr": 2.5e-4},
            {"params": model.tamper_cls_head.parameters(), "lr": 2.5e-4},
        ],
        weight_decay=1e-2,
    )

    def lr_lambda(ep: int):
        if ep < WARMUP_EPOCHS:
            return float(ep + 1) / float(WARMUP_EPOCHS)
        progress = (ep - WARMUP_EPOCHS) / max(1, EPOCHS_PER_FOLD - WARMUP_EPOCHS)
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_epoch = 0
    best_val_score = -1.0

    if RESUME_TRAINING and resume_path.exists():
        state = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        ema_helper.ema.load_state_dict(state["ema_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch = int(state["epoch"])
        best_val_score = float(state["best_val_score"])
        print(f"[Fold {fold_idx}] Resumed from epoch {start_epoch}/{EPOCHS_PER_FOLD} (best Score: {best_val_score:.4f})")

    if start_epoch >= EPOCHS_PER_FOLD:
        print(f"[Fold {fold_idx}] Training already complete.")
        del model, ema_helper, optimizer, scheduler, scaler
        gc.collect()
        torch.cuda.empty_cache()
        return ckpt_path

    for epoch in range(start_epoch, EPOCHS_PER_FOLD):
        t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        valid_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step, (images, masks) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True).float().unsqueeze(1)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits, cls_logit = model(images)
                loss = forensic_metric_loss(logits, cls_logit, masks)

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            train_loss_sum += loss.item()
            valid_batches += 1
            scaler.scale(loss / ACCUM_STEPS).backward()

            if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema_helper.update(model)

        scheduler.step()
        avg_train_loss = train_loss_sum / max(1, valid_batches)

        # Evaluate EMA model using the EXACT competition metric (0.7 IoU + 0.3 Recall)
        eval_model = ema_helper.ema
        eval_model.eval()
        val_scores = []

        with torch.inference_mode():
            for images, masks in val_loader:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True).float().unsqueeze(1)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    logits, cls_logit = eval_model(images)
                gate = torch.sigmoid(cls_logit).view(-1, 1, 1, 1).clamp(min=0.15)
                probs = torch.sigmoid(logits) * gate
                preds = (probs > 0.35).float()
                batch_scores = competition_metric_batch(preds, masks)
                val_scores.append(batch_scores.cpu())

        mean_val_score = torch.cat(val_scores).mean().item()
        elapsed = time.time() - t0
        print(
            f"[Fold {fold_idx}] Epoch [{epoch + 1:02d}/{EPOCHS_PER_FOLD}] ({elapsed:.1f}s) | "
            f"Train Loss: {avg_train_loss:.4f} | Val CompScore (0.7 IoU + 0.3 Rec): {mean_val_score:.4f}"
        )

        if mean_val_score > best_val_score:
            best_val_score = mean_val_score
            torch.save(eval_model.state_dict(), ckpt_path)
            print(f"  --> Saved new best EMA checkpoint: {ckpt_path.name} (Score: {best_val_score:.4f})")

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema_helper.ema.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_score": best_val_score,
            },
            resume_path,
        )

    del model, ema_helper, optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return ckpt_path


trained_ckpts = []
for fold_idx, (train_idx, val_idx) in enumerate(folds):
    ckpt = train_fold(fold_idx, train_idx, val_idx)
    trained_ckpts.append((fold_idx, val_idx, ckpt))


# ==========================================
# 10. Memory-Safe Fold-by-Fold OOF 8x TTA + (Threshold, Min-Pixels) Tuning
# ==========================================
print("\n" + "=" * 70)
print("OOF 8x TTA Evaluation & Joint (Threshold, Min-Pixels) Optimization")
print("=" * 70)

thresholds = np.arange(0.20, 0.65, 0.05)
min_pixel_grid = [0, 64, 150, 300]
grid_scores = {(float(t), mp): [] for t in thresholds for mp in min_pixel_grid}

for fold_idx, val_idx, ckpt_path in trained_ckpts:
    if not ckpt_path.exists():
        continue
    print(f"[OOF Fold {fold_idx}] Running 8x TTA on {len(val_idx)} validation images...")
    val_ds = ForensicSegDataset(full_df.iloc[val_idx], TRAIN_IMG_DIR, transform=val_transform)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=NUM_WORKERS)

    model = TruForDualStreamNet(pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    fold_probs = []
    fold_targets = []
    for images, masks in val_loader:
        images = images.to(device, non_blocking=True)
        fold_probs.append(predict_tta_8x(model, images).half())
        fold_targets.append(masks.unsqueeze(1).float())

    fold_probs = torch.cat(fold_probs, dim=0)
    fold_targets = torch.cat(fold_targets, dim=0)

    for t in thresholds:
        t_val = float(t)
        raw_preds = (fold_probs > t_val).numpy().astype(np.uint8)
        for mp in min_pixel_grid:
            if mp == 0:
                cleaned_t = torch.from_numpy(raw_preds).float()
            else:
                cleaned_np = np.stack(
                    [filter_small_components(raw_preds[i, 0], mp) for i in range(raw_preds.shape[0])],
                    axis=0,
                )[:, None, :, :]
                cleaned_t = torch.from_numpy(cleaned_np).float()
            sc = competition_metric_batch(cleaned_t, fold_targets).mean().item()
            grid_scores[(t_val, mp)].append(sc)

    del model, fold_probs, fold_targets
    gc.collect()
    torch.cuda.empty_cache()

best_thresh = 0.35
best_min_pixels = 64
best_oof_score = -1.0

for (t_val, mp), sc_list in sorted(grid_scores.items()):
    if not sc_list:
        continue
    mean_sc = float(np.mean(sc_list))
    print(f"  thresh={t_val:.2f} | min_pixels={mp:3d} -> OOF CompScore: {mean_sc:.5f}")
    if mean_sc > best_oof_score:
        best_oof_score = mean_sc
        best_thresh = t_val
        best_min_pixels = mp

print(f"\n>>> BEST OOF: thresh={best_thresh:.2f}, min_pixels={best_min_pixels} -> Score={best_oof_score:.5f} <<<")


# ==========================================
# 11. Test Inference (5-Fold Ensemble + 8x TTA + Optimal Post-Processing)
# ==========================================
if TEST_IMG_DIR.exists():
    print("\nRunning Test Set Inference across all trained TruFor-Forensic folds...")
    test_ds = ForensicTestDataset(TEST_IMG_DIR, transform=val_transform)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=NUM_WORKERS)

    active_ckpts = [c for _, _, c in trained_ckpts if c.exists()]
    all_test_probs = None

    for ckpt_path in active_ckpts:
        print(f"  Predicting with {ckpt_path.name}...")
        m = TruForDualStreamNet(pretrained=False).to(device)
        m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        m.eval()

        fold_test_probs = []
        for images, _, _, _ in test_loader:
            images = images.to(device, non_blocking=True)
            fold_test_probs.append(predict_tta_8x(m, images))
        fold_test_probs = torch.cat(fold_test_probs, dim=0)

        all_test_probs = fold_test_probs if all_test_probs is None else (all_test_probs + fold_test_probs)
        del m, fold_test_probs
        gc.collect()
        torch.cuda.empty_cache()

    if all_test_probs is not None and len(active_ckpts) > 0:
        all_test_probs /= float(len(active_ckpts))

        rows = []
        ptr = 0
        for _, img_ids, orig_hs, orig_ws in test_loader:
            bsz = len(img_ids)
            batch_probs = all_test_probs[ptr : ptr + bsz]
            ptr += bsz

            for i in range(bsz):
                oh, ow = int(orig_hs[i]), int(orig_ws[i])
                prob_map = batch_probs[i : i + 1]
                if (oh, ow) != (IMG_SIZE, IMG_SIZE):
                    prob_map = F.interpolate(prob_map, size=(oh, ow), mode="bilinear", align_corners=False)

                # Scale min_pixels proportionally from 1024x1024 to original image resolution
                scale_factor = (oh * ow) / float(IMG_SIZE * IMG_SIZE)
                scaled_min_px = int(round(best_min_pixels * scale_factor))

                pred_mask = (prob_map[0, 0].numpy() > best_thresh).astype(np.uint8)
                pred_mask = filter_small_components(pred_mask, scaled_min_px)
                rows.append({"ID": img_ids[i], "Predicted": mask_to_rle(pred_mask)})

        sub_df = pd.DataFrame(rows, columns=["ID", "Predicted"])
        sub_df.to_csv(OUTPUT_CSV, index=False)
        non_empty = (sub_df["Predicted"] != "").sum()
        print(f"Saved {OUTPUT_CSV} ({len(sub_df)} rows, {non_empty} non-empty masks)!")
