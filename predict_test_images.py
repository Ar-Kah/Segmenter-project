import csv
import os
import stat
import tempfile
from decimal import Decimal
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from . import utils
    from .utils import predict_tiled_mask, rle_to_image
else:
    import utils
    from utils import predict_tiled_mask, rle_to_image

_TEST_CSV = Path("/public/oandersso2/answers.csv")
_TEST_IMAGES = Path("/public/oandersso2/student_package_webp/test/images")
_OUTPUT_DIR = Path("/public/oandersso2/outputs")


def mask_to_rle(mask: np.ndarray) -> str:
    """Encode a binary mask using 1-based, column-major RLE."""
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
        raise ValueError("mask must be a two-dimensional binary array")
    pixels = mask.astype(np.uint8, copy=False).ravel(order="F")
    padded = np.pad(pixels, (1, 1))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return " ".join(
        f"{start + 1} {end - start}"
        for start, end in zip(changes[::2], changes[1::2])
    )


def predict_test_images(trainer, processor, batch_size=1, *, dataset_percentage, threshold=None):
    if not 0 < dataset_percentage <= 1:
        raise ValueError("dataset_percentage must be greater than 0 and at most 1")
    csv_path = _TEST_CSV
    image_dir = _TEST_IMAGES
    output_dir = _OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    percentage = format(Decimal(str(dataset_percentage)) * 100, "f")
    if "." in percentage:
        percentage = percentage.rstrip("0").rstrip(".")
    output_path = output_dir / f"test_{percentage}_{utils._RUNCOUNT}.csv"
    samples = []
    temporary_path = None

    def predict_batch(rows):
        images = []
        for row in rows:
            image_id = row["ID"].strip()
            if not image_id:
                raise ValueError("Test CSV contains an empty ID")
            image_path = image_dir / f"{image_id.zfill(6)}.webp"
            with Image.open(image_path) as source:
                images.append(source.convert("RGB"))

        for row, image in zip(rows, images):
            mask = predict_tiled_mask(trainer, processor, image, threshold=threshold)
            row[prediction_column] = mask_to_rle(mask)
            if len(samples) < 10:
                samples.append({
                    "ID": row["ID"],
                    "annotation": row[prediction_column],
                    "height": str(image.height),
                    "width": str(image.width),
                    "image_path": str(image_dir / f"{row['ID'].strip().zfill(6)}.webp"),
                })
        return rows

    try:
        with csv_path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            fieldnames = reader.fieldnames or []
            prediction_columns = [name for name in ("Prediction", "Predicted") if name in fieldnames]
            if "ID" not in fieldnames or len(prediction_columns) != 1:
                raise ValueError(
                    f"{csv_path} must contain ID and exactly one of Prediction or Predicted"
                )
            prediction_column = prediction_columns[0]
            with tempfile.NamedTemporaryFile(
                mode="w", newline="", encoding="utf-8",
                dir=output_dir, suffix=".csv", delete=False,
            ) as destination:
                temporary_path = Path(destination.name)
                writer = csv.DictWriter(destination, fieldnames=reader.fieldnames)
                writer.writeheader()
                batch = []
                for row in reader:
                    batch.append(row)
                    if len(batch) == batch_size:
                        writer.writerows(predict_batch(batch))
                        batch = []
                if batch:
                    writer.writerows(predict_batch(batch))

        if not samples:
            raise ValueError(f"{csv_path} contains no test images")
        sample_path = rle_to_image(
            samples, num_images=10, output_path=output_dir / "test_samples.png"
        )
        os.chmod(temporary_path, stat.S_IMODE(csv_path.stat().st_mode))
        os.link(temporary_path, output_path)
        utils._RUNCOUNT += 1
        print(f"Saved test annotations to {output_path}")
        print(f"Saved test sample overlay to {sample_path}")
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()