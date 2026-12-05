import csv
import hashlib
import json
from pathlib import Path

from datasets import Dataset, Image

if __package__:
    from .runs import sha256_file
else:
    from runs import sha256_file


def load_split(csv_path, image_dir, *, seed=42, validation_fraction=0.2, percentage=1.0):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation fraction must be between 0 and 1")
    if not 0 < percentage <= 1:
        raise ValueError("dataset percentage must be greater than 0 and at most 1")
    csv_path = Path(csv_path).expanduser().resolve()
    image_dir = Path(image_dir).expanduser().resolve()
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"ID", "annotation", "height", "width"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{csv_path} must contain ID, annotation, height and width")
        rows = list(reader)
    if len(rows) < 2:
        raise ValueError("At least two labeled images are required")
    ids = set()
    image_hashes = []
    for row in rows:
        image_id = (row["ID"] or "").strip()
        if not image_id.isdecimal() or image_id.zfill(6) in ids:
            raise ValueError(f"Invalid or duplicate image ID: {image_id!r}")
        ids.add(image_id.zfill(6))
        if row["annotation"] is None or int(row["height"]) <= 0 or int(row["width"]) <= 0:
            raise ValueError(f"Invalid annotation or image dimensions for {image_id}")
        path = image_dir / f"{image_id.zfill(6)}.webp"
        image_hashes.append((image_id.zfill(6), sha256_file(path)))
        row["ID"] = image_id
        row["image"] = str(path)
    digest = hashlib.sha256()
    digest.update(sha256_file(csv_path).encode())
    digest.update(json.dumps(sorted(image_hashes), separators=(",", ":")).encode())
    dataset = Dataset.from_list(rows).cast_column("image", Image())
    split = dataset.train_test_split(test_size=validation_fraction, seed=seed)

    def subset(part):
        if percentage == 1:
            return part
        count = int(len(part) * percentage)
        if count < 1:
            raise ValueError("dataset percentage selects no images from a split")
        return part.shuffle(seed=seed).select(range(count))

    train, validation = subset(split["train"]), subset(split["test"])
    metadata = {
        "csv": str(csv_path), "images": str(image_dir),
        "fingerprint": digest.hexdigest(), "seed": seed,
        "validation_fraction": validation_fraction, "percentage": percentage,
        "train_ids": list(train["ID"]), "validation_ids": list(validation["ID"]),
    }
    return train, validation, metadata


def select_validation_errors(validation, csv_path, *, count=20, error_rank="rate"):
    """Select ranked error records only after validating their original split."""
    if count <= 0 or error_rank not in ("rate", "count"):
        raise ValueError("count must be positive and error_rank must be rate or count")
    csv_path = Path(csv_path).expanduser().resolve()
    ids = list(validation["ID"])
    indices = {str(image_id).zfill(6): index for index, image_id in enumerate(ids)}
    if len(indices) != len(ids):
        raise ValueError("Validation split contains duplicate IDs")
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"ID", "height", "width", "valid_pixels", "error_pixels"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{csv_path} is missing required validation error columns")
        rows = list(reader)
    if len(rows) < count:
        raise ValueError(f"{csv_path} contains fewer than {count} validation records")
    seen = set()
    heights, widths = validation["height"], validation["width"]
    for row in rows:
        image_id = (row["ID"] or "").strip()
        if not image_id.isdecimal():
            raise ValueError(f"Invalid image ID in {csv_path}: {image_id!r}")
        image_id = image_id.zfill(6)
        if image_id in seen or image_id not in indices:
            raise ValueError(f"Duplicate or non-validation image ID in {csv_path}: {image_id}")
        seen.add(image_id)
        try:
            height, width = int(row["height"]), int(row["width"])
            valid, errors = int(row["valid_pixels"]), int(row["error_pixels"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid image dimensions or error counts for {image_id}") from exc
        index = indices[image_id]
        if (height, width) != (int(heights[index]), int(widths[index])):
            raise ValueError(f"Image dimensions differ from validation split for {image_id}")
        if height <= 0 or width <= 0 or valid != height * width or not 0 <= errors <= valid:
            raise ValueError(f"Invalid pixel counts for {image_id}")
        row.update(ID=image_id, valid_pixels=valid, error_pixels=errors)
    def rank(row):
        rate = row["error_pixels"] / row["valid_pixels"]
        if error_rank == "rate":
            return (-rate, -row["error_pixels"], row["ID"])
        return (-row["error_pixels"], -rate, row["ID"])

    selected = sorted(rows, key=rank)[:count]
    return validation.select([indices[row["ID"]] for row in selected]), {
        "source_csv": str(csv_path),
        "source_sha256": sha256_file(csv_path),
        "error_rank": error_rank,
        "ids": [row["ID"] for row in selected],
        "reference_error_pixels": {row["ID"]: row["error_pixels"] for row in selected},
    }
