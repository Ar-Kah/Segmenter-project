import csv
import math
import re
from bisect import bisect_right
from itertools import chain, islice
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

csv.field_size_limit(10_000_000)

_PROJECT_DIR = Path(__file__).resolve().parent
_DATA_DIR = _PROJECT_DIR


def _next_run_count(output_dir: Path) -> int:
    count = 2
    for output_path in output_dir.glob("*.csv"):
        if output_path.is_file() and re.fullmatch(
            r"(?:output_\d+|test_\d+(?:\.\d+)?_\d+)", output_path.stem
        ):
            count = max(count, int(output_path.stem.rsplit("_", 1)[-1]) + 1)
    return count


_RUNCOUNT = _next_run_count(_PROJECT_DIR / "outputs")

TILE_SIZE = 1024


def tile_boxes(width: int, height: int, tile_size: int = TILE_SIZE):
    """Cover an image with non-overlapping tiles, including partial edge tiles."""
    if width <= 0 or height <= 0 or tile_size <= 0:
        raise ValueError("Image dimensions and tile size must be positive")
    return [
        (left, top, min(left + tile_size, width), min(top + tile_size, height))
        for top in range(0, height, tile_size)
        for left in range(0, width, tile_size)
    ]


class TiledSegmentationDataset(torch.utils.data.Dataset):
    """Produce original-resolution image and mask tiles on demand."""

    def __init__(self, dataset, processor, ignore_index=255, tile_size=TILE_SIZE):
        self.dataset = dataset
        self.processor = processor
        self.ignore_index = ignore_index
        self.tile_size = tile_size
        self.ends = []
        total = 0
        for width, height in zip(dataset["width"], dataset["height"]):
            total += len(tile_boxes(int(width), int(height), tile_size))
            self.ends.append(total)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        row_index = bisect_right(self.ends, index)
        previous_end = self.ends[row_index - 1] if row_index else 0
        row = self.dataset[row_index]
        width, height = int(row["width"]), int(row["height"])
        image = row["image"]
        if image.size != (width, height):
            raise ValueError(f"Image dimensions do not match CSV for {row['ID']}")
        left, top, right, bottom = tile_boxes(width, height, self.tile_size)[index - previous_end]
        image_tile = image.crop((left, top, right, bottom))
        mask = _rle_to_mask(row["annotation"], height, width)[top:bottom, left:right]
        images, boxes = pad_images([image_tile], minimum_size=self.tile_size)
        masks = pad_masks([mask], boxes, images[0].size, self.ignore_index)
        encoded = self.processor(
            images=images,
            segmentation_maps=masks,
            do_resize=False,
            do_reduce_labels=False,
        )
        return {key: value[0] for key, value in encoded.items()}


def pad_images(images: Sequence[Image.Image], minimum_size: int = 1024):
    """Center images on a black canvas large enough for the entire batch."""
    if not images:
        raise ValueError("Cannot pad an empty image batch")
    width = max(minimum_size, *(image.width for image in images))
    height = max(minimum_size, *(image.height for image in images))
    padded_images = []
    boxes = []
    for image in images:
        left = (width - image.width) // 2
        top = (height - image.height) // 2
        canvas = Image.new("RGB", (width, height))
        canvas.paste(image.convert("RGB"), (left, top))
        padded_images.append(canvas)
        boxes.append((left, top, left + image.width, top + image.height))
    return padded_images, boxes


def pad_masks(masks, boxes, size, ignore_index=255):
    """Place masks in their image boxes and ignore the padded area."""
    width, height = size
    padded_masks = []
    for mask, (left, top, right, bottom) in zip(masks, boxes):
        if mask.shape != (bottom - top, right - left):
            raise ValueError("Image and segmentation mask dimensions do not match")
        padded = np.full((height, width), ignore_index, dtype=np.int64)
        padded[top:bottom, left:right] = mask
        padded_masks.append(padded)
    return padded_masks


def make_padding_collator(processor, ignore_index=255):
    """Dynamically center preprocessed examples of different dimensions."""
    black_pixel = processor(
        images=Image.new("RGB", (4, 4)), do_resize=False, return_tensors="pt"
    )["pixel_values"][0, :, 0, 0]

    def collate(examples):
        pixels = [torch.as_tensor(example["pixel_values"]) for example in examples]
        has_labels = ["labels" in example for example in examples]
        if any(has_labels) and not all(has_labels):
            raise ValueError("A batch must either include labels for every image or none")
        labels = (
            [torch.as_tensor(example["labels"]) for example in examples]
            if all(has_labels) else None
        )
        height = max(pixel.shape[-2] for pixel in pixels)
        width = max(pixel.shape[-1] for pixel in pixels)
        batch_pixels = black_pixel[:, None, None].expand(
            len(pixels), -1, height, width
        ).clone()
        batch_labels = (
            torch.full((len(pixels), height, width), ignore_index, dtype=torch.long)
            if labels is not None else None
        )
        for index, pixel in enumerate(pixels):
            image_height, image_width = pixel.shape[-2:]
            top = (height - image_height) // 2
            left = (width - image_width) // 2
            batch_pixels[index, :, top:top + image_height, left:left + image_width] = pixel
            if labels is not None:
                label = labels[index]
                if label.shape != (image_height, image_width):
                    raise ValueError("Processed image and mask dimensions do not match")
                batch_labels[index, top:top + image_height, left:left + image_width] = label
        batch = {"pixel_values": batch_pixels}
        if batch_labels is not None:
            batch["labels"] = batch_labels
        return batch

    return collate


def logits_to_mask(scores: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    """Resize one image's class logits and return its predicted class mask."""
    resized = F.interpolate(
        scores.unsqueeze(0), size=size, mode="bilinear", align_corners=False
    )
    return resized.argmax(dim=1)[0].numpy()


def _predict_tiled(trainer, processor, image, tile_size, tile_batch_size=1):
    if not isinstance(tile_batch_size, int) or isinstance(tile_batch_size, bool) or tile_batch_size <= 0:
        raise ValueError("tile_batch_size must be a positive integer")
    if image.width <= 0 or image.height <= 0 or tile_size <= 0:
        raise ValueError("Image dimensions and tile size must be positive")

    stride = max(1, tile_size * 3 // 4)

    def starts(length):
        last = max(0, length - tile_size)
        return [*range(0, last, stride), last]

    image_boxes = [
        (left, top, min(left + tile_size, image.width), min(top + tile_size, image.height))
        for top in starts(image.height)
        for left in starts(image.width)
    ]
    model = trainer.model
    model.eval()
    result = np.zeros((image.height, image.width), dtype=np.float32)
    counts = np.zeros((image.height, image.width), dtype=np.uint8)
    with torch.inference_mode():
        for start in range(0, len(image_boxes), tile_batch_size):
            batch_boxes = image_boxes[start:start + tile_batch_size]
            tiles = [image.crop(box) for box in batch_boxes]
            padded, boxes = pad_images(tiles, minimum_size=tile_size)
            inputs = processor(images=padded, do_resize=False, return_tensors="pt")
            inputs = inputs.to(trainer.args.device)
            logits = model(**inputs).logits
            if logits.ndim != 4 or logits.shape[0] != len(tiles) or logits.shape[1] != 2:
                raise ValueError("Expected two-class logits for each image tile")
            resized = F.interpolate(
                logits.float(), size=(tile_size, tile_size),
                mode="bilinear", align_corners=False,
            )
            predictions = resized.softmax(dim=1)[:, 1].cpu().numpy()
            for prediction, (left, top, right, bottom), (x1, y1, x2, y2) in zip(
                predictions, batch_boxes, boxes
            ):
                result[top:bottom, left:right] += prediction[y1:y2, x1:x2]
                counts[top:bottom, left:right] += 1
    return result / counts


def predict_tiled_mask(
    trainer, processor, image, tile_size=TILE_SIZE, *, threshold=None, tile_batch_size=1
):
    """Average overlapping tile probabilities and threshold the resulting mask."""
    if threshold is None:
        threshold = 0.5
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    probabilities = _predict_tiled(trainer, processor, image, tile_size, tile_batch_size)
    return (probabilities > threshold).astype(np.uint8)


def score_loss(outputs, labels, num_items_in_batch=None, *, ignore_index=255):
    """Approximate 1 - (0.7 * mIoU + 0.3 * mRecall) for a batch."""
    logits = F.interpolate(
        outputs.logits.float(),
        size=labels.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    probabilities = logits.softmax(dim=1)
    num_classes = probabilities.shape[1]
    valid = labels != ignore_index
    if not valid.any():
        raise ValueError("Cannot compute score loss with no valid labels")
    if ((labels[valid] < 0) | (labels[valid] >= num_classes)).any():
        raise ValueError("Segmentation labels must be valid class indices or the ignore index")

    safe_labels = labels.masked_fill(~valid, 0)
    targets = F.one_hot(safe_labels.long(), num_classes).permute(0, 3, 1, 2)
    valid = valid.unsqueeze(1)
    probabilities = probabilities * valid
    targets = targets * valid
    dimensions = (0, 2, 3)
    intersection = (probabilities * targets).sum(dim=dimensions)
    predicted = probabilities.sum(dim=dimensions)
    actual = targets.sum(dim=dimensions)
    union = predicted + actual - intersection
    iou_defined = union > 0
    recall_defined = actual > 0
    mean_iou = (intersection[iou_defined] / union[iou_defined]).mean()
    mean_recall = (intersection[recall_defined] / actual[recall_defined]).mean()
    return 1 - (0.7 * mean_iou + 0.3 * mean_recall)


def competition_score(confusion_matrix: np.ndarray) -> dict[str, float]:
    """Score dataset-wide pixel counts, excluding classes with undefined metrics."""
    counts = np.asarray(confusion_matrix)
    if counts.shape != (2, 2) or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Confusion matrix must contain nonnegative counts for two classes")
    true_positives = np.diag(counts)
    actual = counts.sum(axis=1)
    predicted = counts.sum(axis=0)
    union = actual + predicted - true_positives
    if not actual.any():
        raise ValueError("Cannot calculate a score without validation pixels")
    mean_iou = np.mean(true_positives[union > 0] / union[union > 0])
    mean_recall = np.mean(true_positives[actual > 0] / actual[actual > 0])
    return {
        "miou": float(mean_iou),
        "mrecall": float(mean_recall),
        "score": float(0.7 * mean_iou + 0.3 * mean_recall),
    }


def select_probability_threshold(
    trainer, processor, dataset, images_dir, *,
    thresholds=None, n_folds=5, seed=42,
):
    """Select a threshold by mean fold score on held-out, original-image records.

    The fixed model is evaluated once per image; folds assess threshold stability,
    not performance of separately trained cross-validation models. Returns the
    chosen threshold and per-threshold fold scores and standard deviations.
    """
    if not isinstance(n_folds, int) or isinstance(n_folds, bool) or not 2 <= n_folds <= len(dataset):
        raise ValueError("n_folds must be an integer between 2 and the number of images")
    if thresholds is None:
        thresholds = [value / 100 for value in range(30, 71, 5)]
    thresholds = tuple(float(value) for value in thresholds)
    if not thresholds or any(not 0 <= value <= 1 for value in thresholds):
        raise ValueError("thresholds must contain values between 0 and 1")
    if len(set(thresholds)) != len(thresholds):
        raise ValueError("thresholds must not contain duplicates")

    fold_indices = np.array_split(np.random.default_rng(seed).permutation(len(dataset)), n_folds)
    counts = np.zeros((n_folds, len(thresholds), 2, 2), dtype=np.int64)
    for fold, indices in enumerate(fold_indices):
        for index in indices:
            row = dataset[int(index)]
            image_path = Path(images_dir) / f"{str(row['ID']).zfill(6)}.webp"
            with Image.open(image_path) as source:
                if source.size != (int(row["width"]), int(row["height"])):
                    raise ValueError(f"Image dimensions do not match CSV for {row['ID']}")
                image = source.convert("RGB")
            probability = _predict_tiled(trainer, processor, image, TILE_SIZE)
            target = _rle_to_mask(row["annotation"], image.height, image.width)
            target_flat = target.ravel().astype(np.int64)
            for threshold_index, threshold in enumerate(thresholds):
                prediction = (probability > threshold).ravel()
                counts[fold, threshold_index] += np.bincount(
                    2 * target_flat + prediction, minlength=4
                ).reshape(2, 2)

    results = []
    for threshold_index, threshold in enumerate(thresholds):
        fold_scores = [
            competition_score(counts[fold, threshold_index])["score"]
            for fold in range(n_folds)
        ]
        results.append({
            "threshold": threshold,
            "fold_scores": fold_scores,
            "mean_score": float(np.mean(fold_scores)),
            "std_score": float(np.std(fold_scores)),
        })
    best = max(results, key=lambda result: result["mean_score"])
    return {"best_threshold": best["threshold"], "results": results}


def evaluate_competition_score(
    trainer, processor, dataset, images_dir, batch_size=1, *,
    error_report_path=None, threshold=None, tile_batch_size=2,
):
    """Evaluate masks, batching tiles and caching up to 20 error masks for plots.

    Reduce tile_batch_size if inference runs out of GPU memory.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not isinstance(tile_batch_size, int) or isinstance(tile_batch_size, bool) or tile_batch_size <= 0:
        raise ValueError("tile_batch_size must be a positive integer")
    counts = np.zeros((2, 2), dtype=np.int64)
    image_errors = []
    cached_errors = []

    def error_rank(row):
        return (
            -row["error_pixels"],
            -(100 * row["error_pixels"] / row["valid_pixels"]),
            row["ID"],
        )

    model = trainer.model
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(dataset), batch_size):
            batch = dataset[start : start + batch_size]
            images = []
            for image_id, height, width in zip(batch["ID"], batch["height"], batch["width"]):
                image_path = Path(images_dir) / f"{str(image_id).zfill(6)}.webp"
                with Image.open(image_path) as source:
                    if source.size != (int(width), int(height)):
                        raise ValueError(f"Image dimensions do not match CSV for {image_id}")
                    images.append(source.convert("RGB"))

            for image, annotation, image_id in zip(
                images, batch["annotation"], batch["ID"]
            ):
                prediction = predict_tiled_mask(
                    trainer, processor, image, threshold=threshold,
                    tile_batch_size=tile_batch_size,
                )
                target = _rle_to_mask(annotation, image.height, image.width)
                image_counts = np.bincount(
                    2 * target.ravel().astype(np.int64) + prediction.ravel(),
                    minlength=4,
                ).reshape(2, 2)
                counts += image_counts
                if error_report_path is not None:
                    row = {
                        "ID": str(image_id),
                        "image_path": str(
                            Path(images_dir) / f"{str(image_id).zfill(6)}.webp"
                        ),
                        "height": image.height,
                        "width": image.width,
                        "valid_pixels": image_counts.sum(),
                        "error_pixels": image_counts[0, 1] + image_counts[1, 0],
                        "false_positive_pixels": image_counts[0, 1],
                        "false_negative_pixels": image_counts[1, 0],
                        "annotation": annotation,
                    }
                    image_errors.append(row)
                    if row["error_pixels"] > 0:
                        row["_prediction"] = prediction
                        cached_errors.append(row)
                        cached_errors.sort(key=error_rank)
                        if len(cached_errors) > 20:
                            del cached_errors.pop()["_prediction"]

    if error_report_path is not None:
        total_errors = sum(row["error_pixels"] for row in image_errors)
        for row in image_errors:
            row["error_rate_percent"] = (
                100 * row["error_pixels"] / row["valid_pixels"]
            )
            row["error_contribution_percent"] = (
                100 * row["error_pixels"] / total_errors if total_errors else 0
            )
        image_errors.sort(key=error_rank)
        report_path = Path(error_report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "ID",
            "image_path",
            "height",
            "width",
            "valid_pixels",
            "error_pixels",
            "error_rate_percent",
            "error_contribution_percent",
            "false_positive_pixels",
            "false_negative_pixels",
        ]
        with report_path.open("w", newline="", encoding="utf-8") as report:
            writer = csv.DictWriter(
                report, fieldnames=fieldnames, extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(image_errors)

        top_errors = [
            row for row in image_errors if row["error_pixels"] > 0
        ][:20]
        columns = 4
        rows = max(1, math.ceil(len(top_errors) / columns))
        figure, axes = plt.subplots(
            rows, columns, figsize=(16, 4 * rows), squeeze=False
        )
        for axis, row in zip(axes.flat, top_errors):
            with Image.open(row["image_path"]) as source:
                image = source.convert("RGB")
            target = _rle_to_mask(
                row["annotation"], row["height"], row["width"]
            )
            prediction = row["_prediction"]
            overlay = np.zeros((*target.shape, 4), dtype=np.float32)
            overlay[(target == 1) & (prediction == 0)] = (1, 0, 0, 0.65)
            overlay[(target == 0) & (prediction == 1)] = (0, 0.75, 1, 0.65)
            axis.imshow(image)
            axis.imshow(overlay)
            axis.set_title(
                f"ID {row['ID']} | {row['error_pixels']:,} wrong "
                f"({row['error_rate_percent']:.1f}%)"
            )
            axis.axis("off")

        for axis in axes.flat[len(top_errors):]:
            axis.axis("off")
        if not top_errors:
            axes.flat[0].text(
                0.5, 0.5, "No misclassified pixels", ha="center", va="center"
            )
            axes.flat[0].axis("off")
        figure.suptitle(
            "Top validation errors (red: missed AI pixels, cyan: false AI pixels)"
        )
        figure.tight_layout()
        figure.savefig(report_path.with_suffix(".png"), dpi=120, bbox_inches="tight")
        plt.close(figure)

    return competition_score(counts)


def _train_batches(batch_size: int) -> Iterator[list[dict[str, str]]]:
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise ValueError("batch_size must be a positive integer")

    csv_path = _DATA_DIR / "train.csv"

    def batches() -> Iterator[list[dict[str, str]]]:
        batch: list[dict[str, str]] = []
        with csv_path.open(newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            missing_columns = {"ID", "annotation"}.difference(
                reader.fieldnames or ()
            )
            if missing_columns:
                raise ValueError(
                    f"{csv_path} is missing required columns: "
                    f"{', '.join(sorted(missing_columns))}"
                )

            for row in reader:
                image_id = (row["ID"] or "").strip()
                if not image_id:
                    raise ValueError(f"{csv_path} contains a row with an empty ID")
                if row["annotation"] is None:
                    raise ValueError(f"{csv_path} has a missing annotation for {image_id}")
                row["ID"] = image_id
                batch.append(row)

                if len(batch) == batch_size:
                    yield batch
                    batch = []

        if batch:
            yield batch

    return batches()


def load_train_x(batch_size: int = 100) -> Iterator[list[Image.Image]]:
    """Yield image batches in training CSV order."""
    row_batches = _train_batches(batch_size)
    images_dir = _DATA_DIR / "train" / "images"

    def batches() -> Iterator[list[Image.Image]]:
        for rows in row_batches:
            images: list[Image.Image] = []
            for row in rows:
                image_id = row["ID"]
                image_path = images_dir / f"{image_id.zfill(6)}.webp"
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"Image for training ID {image_id!r} not found: {image_path}"
                    )
                with Image.open(image_path) as image:
                    images.append(image.copy())
            yield images

    return batches()


def load_train_y(batch_size: int = 100) -> Iterator[list[str]]:
    """Yield RLE annotation batches in training CSV order."""
    row_batches = _train_batches(batch_size)
    return ([row["annotation"] for row in rows] for rows in row_batches)

def load_train(batch_size: int = 100):
    return load_train_x(batch_size), load_train_y(batch_size)


def _rle_to_mask(annotation: str, height: int, width: int) -> np.ndarray:
    flat_mask = np.zeros(height * width, dtype=np.uint8)
    annotation = (annotation or "").strip()
    if not annotation or annotation.lower() in {"nan", "none"}:
        return flat_mask.reshape(height, width)

    values = [int(value) for value in annotation.split()]
    if len(values) % 2:
        raise ValueError("RLE annotation must contain start/length pairs")

    for start, length in zip(values[0::2], values[1::2]):
        index = start - 1
        if index < 0 or length < 0 or index + length > flat_mask.size:
            raise ValueError(
                f"RLE run ({start}, {length}) is outside a {height}x{width} mask"
            )
        flat_mask[index : index + length] = 1

    # The dataset RLE is 1-based and column-major.
    return flat_mask.reshape(width, height).T


def rle_to_image(
    records: Sequence[Mapping[str, str]] | None = None,
    num_images: int = 10,
    output_path: str | Path | None = None,
) -> Path:
    """Save a grid of images with AI-generated (RLE value 1) pixels tinted red."""
    if num_images <= 0:
        raise ValueError("num_images must be greater than zero")

    if records is None:
        rows = islice(chain.from_iterable(_train_batches(num_images)), num_images)
        selected_records = [
            {
                **row,
                "image_path": str(_DATA_DIR / "train" / "images" / f"{row['ID'].zfill(6)}.webp"),
            }
            for row in rows
        ]
    else:
        selected_records = list(records[:num_images])
    if not selected_records:
        raise ValueError("No image records were provided")

    columns = min(5, len(selected_records))
    rows = math.ceil(len(selected_records) / columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(4 * columns, 4 * rows), squeeze=False
    )

    for ax, record in zip(axes.flat, selected_records):
        image_path = Path(record["image_path"])
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        height = int(record["height"])
        width = int(record["width"])
        if image.size != (width, height):
            raise ValueError(
                f"{image_path} is {image.height}x{image.width}, "
                f"but its CSV row says {height}x{width}"
            )

        mask = _rle_to_mask(record.get("annotation", ""), height, width)
        ax.imshow(image)
        ax.imshow(
            np.ma.masked_where(mask == 0, mask),
            cmap="Reds",
            alpha=0.45,
            vmin=0,
            vmax=1,
        )
        ax.set_title(record.get("ID", image_path.stem))
        ax.axis("off")

    for ax in axes.flat[len(selected_records) :]:
        ax.axis("off")

    figure.tight_layout()
    destination = (
        Path(output_path)
        if output_path is not None
        else _PROJECT_DIR / "outputs" / "train_samples.png"
    )
    if not destination.is_absolute():
        destination = _PROJECT_DIR / destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return destination