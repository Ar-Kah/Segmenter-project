from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import pandas as pd
from PIL import Image
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

# ==========================================
# 1. Configuration (Update paths/weights as needed)
# ==========================================
path_to_dataset = "./student_package_webp/test/images"
test_dir = Path(path_to_dataset)
ckpt_dir = Path("checkpoints_max_acc")
output_csv = Path("submission.csv")

IMG_SIZE = 1024
THRESHOLD = 0.30
USE_8X_TTA = True

# Automatically uses whichever fold checkpoints exist in checkpoints_max_acc/
ENSEMBLE_SPECS = [
    {
        "name": "convnext_base_unetpp",
        "weight": 0.55,
        "folds": [0, 1, 2, 3, 4],
        "builder": lambda: smp.UnetPlusPlus(
            encoder_name="tu-convnext_base",
            encoder_weights=None,  # Weights loaded from local checkpoint (no internet needed)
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
        "folds": [0, 1, 2, 3, 4],
        "builder": lambda: smp.FPN(
            encoder_name="mit_b4",
            encoder_weights=None,  # Weights loaded from local checkpoint (no internet needed)
            in_channels=3,
            classes=1,
        ),
    },
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch version:", torch.__version__)
print("CUDA version in PyTorch:", torch.version.cuda)
print("Device:", device)

val_transform = A.Compose([
    A.Resize(height=IMG_SIZE, width=IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])


# ==========================================
# 2. Model Loading & 8x TTA Ensemble Inference
# ==========================================
def load_ensemble(ckpt_dir: Path, device: torch.device):
    """Load all available trained fold checkpoints across both model families."""
    loaded_models = []
    for spec in ENSEMBLE_SPECS:
        for fold_idx in spec["folds"]:
            ckpt_path = ckpt_dir / f"model_{spec['name']}_fold{fold_idx}.pth"
            if not ckpt_path.is_file():
                continue
            model = spec["builder"]().to(device)
            state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
            model.eval()
            loaded_models.append({
                "tag": f"{spec['name']}_fold{fold_idx}",
                "weight": float(spec["weight"]),
                "model": model,
            })
            print(f"Loaded checkpoint: {ckpt_path} (weight={spec['weight']})")

    if not loaded_models:
        raise FileNotFoundError(
            f"No model checkpoints found in {ckpt_dir.resolve()}. "
            "Expected files like model_convnext_base_unetpp_fold0.pth or model_mit_b4_fpn_fold0.pth."
        )

    total_w = sum(m["weight"] for m in loaded_models)
    for m in loaded_models:
        m["norm_weight"] = m["weight"] / total_w

    print(f"Total active ensemble models: {len(loaded_models)}")
    return loaded_models


def predict_single_model_prob(model, x: torch.Tensor, use_8x_tta: bool = True) -> torch.Tensor:
    """Return probability map [1, 1, H, W] using 8x dihedral TTA (or 1x forward)."""
    use_amp = x.device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        if not use_8x_tta:
            return torch.sigmoid(model(x)).float()

        prob_sum = None
        for k in range(4):
            rot_in = torch.rot90(x, k=k, dims=[2, 3])
            p_rot = torch.rot90(torch.sigmoid(model(rot_in)), k=-k, dims=[2, 3])

            flip_in = torch.flip(rot_in, dims=[3])
            p_flip = torch.rot90(torch.flip(torch.sigmoid(model(flip_in)), dims=[3]), k=-k, dims=[2, 3])

            view_avg = 0.5 * (p_rot + p_flip)
            prob_sum = view_avg if prob_sum is None else (prob_sum + view_avg)

        return (0.25 * prob_sum).float()


def predict_binary_mask(models, image: Image.Image, device: torch.device) -> np.ndarray:
    """
    Predict a full-resolution binary mask from a PIL RGB image.
    Returns: np.ndarray of shape (image.height, image.width), values only 0 or 1.
    """
    img_np = np.array(image)
    x = val_transform(image=img_np)["image"].unsqueeze(0).to(device)

    with torch.inference_mode():
        ensemble_prob = None
        for item in models:
            prob = predict_single_model_prob(item["model"], x, use_8x_tta=USE_8X_TTA)
            weighted_prob = item["norm_weight"] * prob
            ensemble_prob = weighted_prob if ensemble_prob is None else (ensemble_prob + weighted_prob)

        prob_orig = F.interpolate(
            ensemble_prob,
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False,
        )
        mask = (prob_orig[0, 0] > THRESHOLD).cpu().numpy().astype(np.uint8)

    return mask


# ==========================================
# 3. Shared RLE Encoder (Row-Major, 1-Based)
# ==========================================
def mask_to_rle(mask: np.ndarray) -> str:
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
        raise ValueError("Predicted mask must be 2D and contain only 0/1")
    pixels = mask.astype(np.uint8).ravel(order="F")
    padded = np.pad(pixels, (1, 1), constant_values=0)
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts = changes[::2] + 1
    lengths = changes[1::2] - changes[::2]
    return " ".join(str(v) for pair in zip(starts, lengths) for v in pair)


assert mask_to_rle(np.array([[0, 0, 1, 1, 1], [0, 0, 0, 0, 1]], dtype=np.uint8)) == "5 1 7 1 9 2"
print("RLE encoder check passed")

# ==========================================
# 4. Inference Verification & CSV Export
# ==========================================
def run_test(test_dir: Path, ckpt_dir: Path, output_csv: Path, device: torch.device) -> pd.DataFrame:
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test image directory not found: {test_dir}")
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    images = sorted(
        p for p in test_dir.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )
    if not images:
        raise ValueError(f"No images found in {test_dir}")

    ids = [p.stem for p in images]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate image IDs across file extensions")

    models = load_ensemble(ckpt_dir, device)
    rows = []
    non_empty_count = 0

    for index, path in enumerate(images, 1):
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            height, width = rgb.height, rgb.width
            mask = np.asarray(predict_binary_mask(models, rgb, device))

        if mask.shape != (height, width):
            raise ValueError(f"{path.name}: expected {(height, width)}, got {mask.shape}")

        if mask.any():
            non_empty_count += 1

        rle = mask_to_rle(mask)
        rows.append({"ID": path.stem, "Predicted": rle})

        if index == 1 or index % 100 == 0 or index == len(images):
            print(f"Processed {index}/{len(images)} images")

    df = pd.DataFrame(rows, columns=["ID", "Predicted"])
    df.to_csv(output_csv, index=False)
    print(f"PASS: ensemble loaded and {len(df)} masks predicted ({non_empty_count} non-empty)")
    print(f"Saved: {output_csv}")
    print(df.assign(Predicted=df.Predicted.str.slice(0, 70)).head())
    return df


if __name__ == "__main__":
    run_test(test_dir, ckpt_dir, output_csv, device)
