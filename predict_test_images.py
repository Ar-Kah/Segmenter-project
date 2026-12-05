import csv
import os
import random
import stat
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .utils import TILE_BLENDING, TILE_OVERLAP, TILE_SIZE, predict_tiled_mask, rle_to_image
else:
    from utils import TILE_BLENDING, TILE_OVERLAP, TILE_SIZE, predict_tiled_mask, rle_to_image


def mask_to_rle(mask: np.ndarray) -> str:
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
        raise ValueError("mask must be a two-dimensional binary array")
    padded = np.pad(mask.astype(np.uint8, copy=False).ravel(order="F"), (1, 1))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return " ".join(
        f"{start + 1} {end - start}" for start, end in zip(changes[::2], changes[1::2])
    )


def predict_test_images(
    trainer, processor, *, csv_path, image_dir, output_dir, sample_count=10,
    seed=42, threshold=0.5, tile_size=TILE_SIZE, tile_batch_size=1, tile_overlap=TILE_OVERLAP,
    tile_blending=TILE_BLENDING, global_sizes=None, global_blend="mean",
):
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    csv_path, image_dir, output_dir = Path(csv_path), Path(image_dir), Path(output_dir)
    with csv_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fieldnames = reader.fieldnames or []
        columns = [name for name in ("Prediction", "Predicted") if name in fieldnames]
        if "ID" not in fieldnames or len(columns) != 1:
            raise ValueError(f"{csv_path} must contain ID and exactly one of Prediction or Predicted")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{csv_path} contains no test images")
    ids = [(row.get("ID") or "").strip() for row in rows]
    normalized = [value.zfill(6) for value in ids]
    if any(not value or not value.isdecimal() for value in ids) or len(set(normalized)) != len(ids):
        raise ValueError("Test image IDs must be unique nonempty numeric IDs")
    selected = set(random.Random(seed).sample(sorted(ids), min(sample_count, len(ids))))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "predictions.csv"
    samples = []
    images_with_ai = 0
    predicted_ai_pixels = 0
    total_pixels = 0
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=output_dir, suffix=".csv", delete=False,
        ) as destination:
            temporary_path = Path(destination.name)
            writer = csv.DictWriter(destination, fieldnames=fieldnames)
            writer.writeheader()
            for index, (row, image_id) in enumerate(zip(rows, ids), start=1):
                if index == 1 or index % 10 == 0 or index == len(rows):
                    print(f"Test: starting image {index}/{len(rows)}", flush=True)
                image_path = image_dir / f"{image_id.zfill(6)}.webp"
                with Image.open(image_path) as source:
                    image = source.convert("RGB")
                mask = predict_tiled_mask(
                    trainer, processor, image, tile_size=tile_size,
                    threshold=threshold, tile_batch_size=tile_batch_size, tile_overlap=tile_overlap,
                    tile_blending=tile_blending,
                    global_sizes=global_sizes, global_blend=global_blend,
                )
                row[columns[0]] = mask_to_rle(mask)
                ai_pixels = int(np.count_nonzero(mask))
                images_with_ai += ai_pixels > 0
                predicted_ai_pixels += ai_pixels
                total_pixels += image.width * image.height
                writer.writerow(row)
                if image_id in selected:
                    samples.append({
                        "ID": image_id, "annotation": row[columns[0]],
                        "height": str(image.height), "width": str(image.width),
                        "image_path": str(image_path),
                    })
        os.chmod(temporary_path, stat.S_IMODE(csv_path.stat().st_mode))
        os.link(temporary_path, output_path)
        rle_to_image(samples, num_images=sample_count, output_path=output_dir / "samples.png")
        return {
            "prediction_csv": str(output_path), "sample_ids": [row["ID"] for row in samples],
            "image_count": len(rows), "images_with_ai": images_with_ai,
            "predicted_ai_pixels": predicted_ai_pixels, "total_pixels": total_pixels,
        }
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
