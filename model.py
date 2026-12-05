# BEST THUS FAR:
# CUDA_VISIBLE_DEVICES="6" env -u PYTHONPATH "$HOME/trufor-env/bin/python" -u   /public/oandersso2/trufor/model.py predict   --checkpoint "$RUN/checkpoints/checkpoint-3255"   --run-dir "$RUN"   --inference validation   --train-images /public/oandersso2/student_package_webp/train/images   --tile-size 768  --tile-overlap 75 --tile-batch-size 1   --tile-blending uniform --threshold 0.60   --global-sizes 10000 --global-blend mean   --validation-top-errors "$ERRORS" --validation-top-n 20   --comment "global-tta-top-20-uniform-tz-1024-gs-10k-to-75"

import argparse
import csv
import hashlib
import json
import os
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import TrainingArguments, set_seed

if __package__:
    from .checkpoints import ExperimentTrainer, TrainingDatasetEpochCallback, resume_state, verify_best
    from .data import load_split, select_validation_errors
    from .predict_test_images import predict_test_images
    from .runs import environment_versions, new_directory, read_json, sha256_file, snapshot_source, write_json
    from .trufor_backend import DEFAULT_WEIGHTS, load_components as load_trufor, set_attention_query_chunk_size, source_fingerprint
    from .utils import TILE_BLENDING, TILE_BLENDING_MODES, TILE_OVERLAP, TILE_SIZE, TiledSegmentationDataset, evaluate_competition_score, evaluate_competition_thresholds, make_padding_collator, score_loss
else:
    from checkpoints import ExperimentTrainer, TrainingDatasetEpochCallback, resume_state, verify_best
    from data import load_split, select_validation_errors
    from predict_test_images import predict_test_images
    from runs import environment_versions, new_directory, read_json, sha256_file, snapshot_source, write_json
    from trufor_backend import DEFAULT_WEIGHTS, load_components as load_trufor, set_attention_query_chunk_size, source_fingerprint
    from utils import TILE_BLENDING, TILE_BLENDING_MODES, TILE_OVERLAP, TILE_SIZE, TiledSegmentationDataset, evaluate_competition_score, evaluate_competition_thresholds, make_padding_collator, score_loss


MODELS = {"trufor": "grip-unina/TruFor"}
DEFAULT_TRAIN_CSV = "/public/oandersso2/student_package_webp/train.csv"
DEFAULT_TRAIN_IMAGES = "/public/oandersso2/student_package_webp/train/images"
DEFAULT_TEST_CSV = "/public/oandersso2/answers.csv"
DEFAULT_TEST_IMAGES = "/public/oandersso2/student_package_webp/test/images"
def build_parser():
    parser = argparse.ArgumentParser(description="Train and evaluate segmentation experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    predict = commands.add_parser("predict")
    for sub in (train, predict):
        sub.add_argument("--model", choices=MODELS, default=None)
        sub.add_argument("--train-csv")
        sub.add_argument("--train-images")
        sub.add_argument("--test-csv", default=DEFAULT_TEST_CSV)
        sub.add_argument("--test-images", default=DEFAULT_TEST_IMAGES)
        sub.add_argument("--seed", type=int)
        sub.add_argument("--validation-fraction", type=float)
        sub.add_argument("--dataset-percentage", type=float)
        sub.add_argument("--threshold", type=float)
        sub.add_argument("--tile-size", type=int)
        sub.add_argument("--tile-batch-size", type=int, default=2)
        sub.add_argument("--tile-overlap", type=float, help="Inference tile overlap percentage (default: 25)")
        sub.add_argument("--tile-blending", choices=TILE_BLENDING_MODES, help="Inference tile blending (default: uniform)")
        sub.add_argument(
            "--global-sizes", type=int, nargs="+",
            help="Add full-image and horizontal-flip passes at these maximum side lengths",
        )
        sub.add_argument("--global-blend", choices=("mean", "max"), default="mean")
        sub.add_argument(
            "--attention-query-chunk-size", type=int,
            help="Limit attention query positions per chunk during inference",
        )
        sub.add_argument("--sample-count", type=int, default=10)
        sub.add_argument("--sample-seed", type=int, default=42)
        sub.add_argument("--inference", choices=("validation", "test", "both"), default="both")
        sub.add_argument("--error-rank", choices=("rate", "count"), default="rate")
        sub.add_argument("--comment")
    train.add_argument("--init", choices=("random", "pretrained", "checkpoint"))
    train.add_argument("--checkpoint")
    train.add_argument("--pretrained-weights", default=str(DEFAULT_WEIGHTS))
    train.add_argument("--resume")
    train.add_argument("--output-root", default="v2/v2_trufor/runs")
    train.add_argument("--save-best", action="store_true")
    train.add_argument("--save-strategy", choices=("epoch", "steps"), default="epoch")
    train.add_argument("--save-steps", type=int)
    train.add_argument("--save-total-limit", type=int)
    train.add_argument("--save-only-model", action="store_true")
    train.add_argument("--epochs", type=float, default=3)
    train.add_argument("--batch-size", type=int, default=5)
    train.add_argument("--gradient-accumulation-steps", type=int, default=8)
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--random-crops", action="store_true", help="Randomize the position of each training crop")
    train.add_argument("--global-train-size", type=int, help="Enable full-image training at this maximum side length")
    train.add_argument(
        "--global-train-probability", type=float,
        help="Fraction of training examples sampled as full images (default: 0.25 when enabled)",
    )
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--run-dir")
    predict.add_argument("--output-root", default="v2/v2_trufor/runs")
    predict.add_argument(
        "--thresholds", type=float, nargs="+",
        help="Evaluate these thresholds on validation and use the best for test prediction",
    )
    predict.add_argument("--validation-top-errors", help="Select validation images from a previous errors.csv")
    predict.add_argument("--validation-top-n", type=int, default=20)
    return parser


def validate_args(args, parser):
    if args.command == "train":
        if bool(args.init) == bool(args.resume):
            parser.error("train requires exactly one of --init and --resume")
        if (args.init == "checkpoint") != bool(args.checkpoint):
            parser.error("--checkpoint is required only with --init checkpoint")
        if args.save_strategy == "steps" and (args.save_steps is None or args.save_steps <= 0):
            parser.error("--save-strategy steps requires a positive --save-steps")
        if args.save_strategy == "epoch" and args.save_steps is not None:
            parser.error("--save-steps is only valid with --save-strategy steps")
        if args.save_total_limit is not None and args.save_total_limit <= 0:
            parser.error("--save-total-limit must be positive")
        if args.epochs <= 0 or args.batch_size <= 0 or args.gradient_accumulation_steps <= 0 or args.workers < 0:
            parser.error("epochs, batch size and accumulation steps must be positive; workers cannot be negative")
        if args.global_train_size is not None and args.global_train_size < 64:
            parser.error("--global-train-size must be at least 64 pixels")
        if args.global_train_probability is not None:
            if args.global_train_size is None or not 0 < args.global_train_probability < 1:
                parser.error("--global-train-probability requires --global-train-size and must be between 0 and 1")
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            parser.error("distributed training is not supported by this workflow")
    elif args.thresholds is not None:
        if args.threshold is not None:
            parser.error("--threshold and --thresholds cannot be used together")
        if args.inference == "test":
            parser.error("--thresholds requires validation; use --inference validation or both")
        if any(not 0 <= value <= 1 for value in args.thresholds):
            parser.error("--thresholds must contain values between 0 and 1")
        if len(set(args.thresholds)) != len(args.thresholds):
            parser.error("--thresholds must not contain duplicates")
    if args.attention_query_chunk_size is not None and args.attention_query_chunk_size <= 0:
        parser.error("--attention-query-chunk-size must be positive")
    if args.global_sizes is not None:
        if any(size < 64 for size in args.global_sizes):
            parser.error("--global-sizes must be at least 64 pixels")
        if len(set(args.global_sizes)) != len(args.global_sizes):
            parser.error("--global-sizes must not contain duplicates")
    elif args.global_blend != "mean":
        parser.error("--global-blend requires --global-sizes")
    if args.command == "predict":
        if args.validation_top_n <= 0:
            parser.error("--validation-top-n must be positive")
        if not args.validation_top_errors and args.validation_top_n != 20:
            parser.error("--validation-top-n requires --validation-top-errors")
        if args.validation_top_errors:
            if args.inference != "validation" or args.global_sizes is None:
                parser.error("--validation-top-errors requires --inference validation and --global-sizes")
            if args.thresholds is not None or args.threshold is None:
                parser.error("--validation-top-errors requires an explicit fixed --threshold")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.tile_size is not None and args.tile_size <= 0:
        parser.error("--tile-size must be positive")
    if args.tile_size is not None and args.tile_size < 64:
        parser.error("--tile-size must be at least 64 for TruFor")
    if args.tile_overlap is not None and not 0 <= args.tile_overlap < 100:
        parser.error("--tile-overlap must be at least 0 and less than 100 percent")
    if args.sample_count <= 0 or args.tile_batch_size <= 0:
        parser.error("sample count and tile batch size must be positive")


def source_manifest(checkpoint):
    checkpoint = Path(checkpoint).expanduser().resolve()
    for directory in (checkpoint, *checkpoint.parents):
        path = directory / "manifest.json"
        if path.is_file():
            return directory, read_json(path)
    return None, None


def resolve_defaults(args, source):
    source = source or {}
    data = source.get("data", {})
    options = source.get("options", {})
    defaults = {
        "model": source.get("model", "trufor"),
        "train_csv": data.get("csv", DEFAULT_TRAIN_CSV),
        "train_images": data.get("images", DEFAULT_TRAIN_IMAGES),
        "seed": data.get("seed", 42),
        "validation_fraction": data.get("validation_fraction", 0.2),
        "dataset_percentage": data.get("percentage", 1.0),
        "threshold": options.get("threshold", 0.5),
        "tile_size": options.get("tile_size", TILE_SIZE),
        "tile_overlap": options.get("tile_overlap", TILE_OVERLAP),
        "tile_blending": options.get("tile_blending", TILE_BLENDING),
    }
    for key, default in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, default)
    if args.command == "train" and args.global_train_probability is None:
        args.global_train_probability = 0.25 if args.global_train_size is not None else 0.0
    if args.model not in MODELS:
        raise ValueError(f"Checkpoint model {args.model!r} is not supported by this TruFor workflow")
    if args.tile_blending not in TILE_BLENDING_MODES:
        raise ValueError(f"Unsupported tile blending: {args.tile_blending!r}")


def processor_fingerprint(processor):
    data = processor.to_dict()
    data.pop("_name_or_path", None)
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


def load_components(model_key, initialization, checkpoint=None, *, train_noiseprint=False,
                    pretrained_weights=DEFAULT_WEIGHTS):
    if model_key not in MODELS:
        raise ValueError(f"Unsupported model: {model_key}")
    model, processor, reference = load_trufor(
        initialization, checkpoint, train_noiseprint=train_noiseprint,
        pretrained_weights=pretrained_weights,
    )
    if checkpoint and Path(checkpoint).is_dir():
        config_path = Path(checkpoint) / "preprocessor_config.json"
        if not config_path.is_file() or read_json(config_path) != processor.to_dict():
            raise ValueError(f"Missing or incompatible TruFor processor configuration: {config_path}")
    return model, processor, reference


def train_settings(args, processor):
    return {
        "model": args.model, "model_id": MODELS[args.model],
        "processor_sha256": processor_fingerprint(processor),
        "trufor_source_sha256": source_fingerprint(),
        "training": {
            "epochs": args.epochs, "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "workers": args.workers, "fp16": args.fp16, "save_strategy": args.save_strategy,
            "save_steps": args.save_steps, "save_total_limit": args.save_total_limit,
            "save_best": args.save_best, "save_only_model": args.save_only_model,
            "threshold": args.threshold, "tile_size": args.tile_size,
            "tile_batch_size": args.tile_batch_size,
            "tile_overlap": args.tile_overlap,
            "tile_blending": args.tile_blending,
            "random_crops": args.random_crops,
            "global_train_size": args.global_train_size,
            "global_train_probability": args.global_train_probability,
            "global_sizes": args.global_sizes,
            "global_blend": args.global_blend,
            "attention_query_chunk_size": args.attention_query_chunk_size,
            "train_noiseprint": args.train_noiseprint,
        },
    }


def compatibility_state(args, processor, data):
    settings = train_settings(args, processor)
    versions = environment_versions()
    settings["versions"] = {
        name: versions[name] for name in (
            "python", "torch", "torchvision", "transformers", "accelerate", "datasets",
            "numpy", "timm", "yacs", "safetensors",
        )
    }
    settings["source_hashes"] = {
        path.name: sha256_file(path) for path in sorted(Path(__file__).resolve().parent.glob("*.py"))
    }
    settings["data"] = {key: data[key] for key in (
        "fingerprint", "seed", "validation_fraction", "percentage", "train_ids", "validation_ids",
    )}
    return settings


def inference_report(output, args, checkpoint, selection, elapsed, metrics, test):
    lines = [
        "Inference report",
        f"Model: {args.model}",
        f"Checkpoint: {Path(checkpoint).resolve()} ({selection})",
        *([f"Comment: {args.comment}"] if args.comment is not None else []),
        f"Threshold: {args.threshold}",
        f"Tile size: {args.tile_size}; tile batch size: {args.tile_batch_size}",
        f"Tile overlap: {args.tile_overlap}%",
        f"Tile blending: {args.tile_blending}",
        f"Elapsed: {elapsed:.1f} seconds",
        "TruFor predicts manipulation anomalies; these are not guaranteed AI-generated pixels.",
        "",
    ]
    if metrics is not None:
        errors_path = output / "validation" / "errors.csv"
        image_count = total_errors = total_pixels = false_positives = false_negatives = 0
        worst = []
        with errors_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                image_count += 1
                errors = int(row["error_pixels"])
                total_errors += errors
                total_pixels += int(row["valid_pixels"])
                false_positives += int(row["false_positive_pixels"])
                false_negatives += int(row["false_negative_pixels"])
                if errors and len(worst) < 5:
                    worst.append(
                        f"  ID {row['ID']}: {float(row['error_rate_percent']):.2f}%"
                        f" ({errors:,} incorrect pixels)"
                    )
        lines.extend([
            "Validation (labeled)",
            f"Validation images: {image_count}",
            f"Competition score: {metrics['score']:.4f}",
            f"Mean IoU: {metrics['miou']:.4f}",
            f"Mean recall: {metrics['mrecall']:.4f}",
            f"Incorrect pixels: {total_errors:,} / {total_pixels:,} ({100 * total_errors / total_pixels:.2f}%)",
            f"False AI pixels: {false_positives:,}; missed AI pixels: {false_negatives:,}",
            f"Highest errors (ranked by {'error rate' if args.error_rank == 'rate' else 'incorrect pixel count'}):",
            *(worst or ["  No misclassified pixels."]),
            "Details: validation/errors.csv, validation/errors.png, validation/metrics.json",
            "",
        ])
    else:
        lines.extend(["Validation: not requested", ""])
    if test is not None:
        lines.extend([
            "Test predictions (unlabeled; accuracy is not available)",
            f"Test images: {test['image_count']}",
            f"Images with predicted AI pixels: {test['images_with_ai']}",
            f"Predicted AI pixels: {test['predicted_ai_pixels']:,} / {test['total_pixels']:,}"
            f" ({100 * test['predicted_ai_pixels'] / test['total_pixels']:.2f}%)",
            f"Random sample images: {len(test['sample_ids'])} (seed {args.sample_seed})",
            "Details: test/predictions.csv, test/samples.png",
        ])
    else:
        lines.append("Test prediction: not requested")
    return "\n".join(lines) + "\n"


def run_inference(args, run_dir, checkpoint, selection, processor=None, validation=None, data=None):
    start = time.perf_counter()
    output = new_directory(Path(run_dir) / "inference", args.model, args.comment)
    thresholds = getattr(args, "thresholds", None)
    global_sizes = getattr(args, "global_sizes", None)
    global_blend = getattr(args, "global_blend", "mean")
    validation_subset = getattr(args, "validation_subset", None)
    attention_query_chunk_size = getattr(args, "attention_query_chunk_size", None)
    record = {
        "status": "running", "checkpoint": str(Path(checkpoint).resolve()),
        "comment": args.comment,
        "selection": selection, "operations": args.inference,
        "threshold": None if thresholds is not None else args.threshold, "error_rank": args.error_rank,
        "sample_seed": args.sample_seed, "sample_count": args.sample_count,
        "tile_size": args.tile_size, "tile_batch_size": args.tile_batch_size,
        "tile_overlap": args.tile_overlap,
        "tile_blending": args.tile_blending,
    }
    if thresholds is not None:
        record["thresholds"] = thresholds
    if attention_query_chunk_size is not None:
        record["attention_query_chunk_size"] = attention_query_chunk_size
    if global_sizes is not None:
        record["global_sizes"] = global_sizes
        record["global_blend"] = global_blend
        record["global_horizontal_flip"] = True
    if validation_subset is not None:
        record["validation_subset"] = validation_subset
    write_json(output / "manifest.json", record)
    metrics = test = None
    try:
        model, loaded_processor, _ = load_components(args.model, "checkpoint", checkpoint)
        if attention_query_chunk_size is not None:
            set_attention_query_chunk_size(model, attention_query_chunk_size)
        if processor is not None and processor_fingerprint(processor) != processor_fingerprint(loaded_processor):
            raise ValueError("Selected checkpoint processor differs from training processor")
        processor = loaded_processor
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        evaluator = SimpleNamespace(model=model, args=SimpleNamespace(device=device))
        if args.inference in ("validation", "both"):
            if validation is None:
                _, validation, data = load_split(
                    args.train_csv, args.train_images, seed=args.seed,
                    validation_fraction=args.validation_fraction, percentage=args.dataset_percentage,
                )
            record["data"] = data
            if thresholds is not None:
                print(f"Evaluating {len(thresholds)} thresholds on validation.", flush=True)
                sweep = evaluate_competition_thresholds(
                    evaluator, processor, validation, args.train_images, thresholds,
                    error_report_path=output / "validation" / "errors.csv",
                    tile_size=args.tile_size, tile_batch_size=args.tile_batch_size,
                    tile_overlap=args.tile_overlap,
                    tile_blending=args.tile_blending,
                    global_sizes=global_sizes, global_blend=global_blend,
                    error_rank=args.error_rank,
                )
                args.threshold = sweep["best_threshold"]
                record["threshold"] = args.threshold
                metrics = {
                    key: value for key, value in next(
                        result for result in sweep["results"] if result["threshold"] == args.threshold
                    ).items() if key != "threshold"
                }
                write_json(output / "validation" / "thresholds.json", sweep)
                print(f"Selected threshold: {args.threshold} (score {metrics['score']:.6f})", flush=True)
            else:
                metrics = evaluate_competition_score(
                    evaluator, processor, validation, args.train_images,
                    error_report_path=output / "validation" / "errors.csv",
                    threshold=args.threshold, tile_size=args.tile_size,
                    tile_batch_size=args.tile_batch_size, tile_overlap=args.tile_overlap,
                    tile_blending=args.tile_blending,
                    global_sizes=global_sizes, global_blend=global_blend,
                    comparison_report_path=(
                        output / "validation" / "comparison.png" if validation_subset else None
                    ),
                    reference_errors=(
                        validation_subset["reference_error_pixels"] if validation_subset else None
                    ),
                    error_rank=args.error_rank,
                )
            write_json(output / "validation" / "metrics.json", metrics)
        if args.inference in ("test", "both"):
            test = predict_test_images(
                evaluator, processor, csv_path=args.test_csv, image_dir=args.test_images,
                output_dir=output / "test", sample_count=args.sample_count, seed=args.sample_seed,
                threshold=args.threshold, tile_size=args.tile_size, tile_batch_size=args.tile_batch_size,
                tile_overlap=args.tile_overlap,
                tile_blending=args.tile_blending,
                global_sizes=global_sizes, global_blend=global_blend,
            )
            record["test"] = test
        report = inference_report(
            output, args, checkpoint, selection, time.perf_counter() - start, metrics, test,
        )
        if global_sizes is not None:
            report += f"\nGlobal sizes: {global_sizes}; horizontal flip: yes; blend: {global_blend}\n"
        if attention_query_chunk_size is not None:
            report += f"Attention query chunk size: {attention_query_chunk_size}\n"
        if validation_subset is not None:
            with (output / "validation" / "comparison.csv").open(newline="", encoding="utf-8") as stream:
                mismatches = [row["ID"] for row in csv.DictReader(stream)
                              if row["baseline_matches_reference"] != "True"]
            record["baseline_mismatch_ids"] = mismatches
            report += (
                f"Validation subset: {len(validation_subset['ids'])} images selected by "
                f"error {validation_subset['error_rank']}.\n"
                "Comparison: validation/comparison.png and validation/comparison.csv\n"
                f"Recomputed baseline differs from the reference CSV for {len(mismatches)} images.\n"
            )
            if mismatches:
                print(
                    "WARNING: Recomputed baseline error counts differ from the reference CSV "
                    f"for {len(mismatches)} images; check the original inference settings.",
                    flush=True,
                )
        (output / "report.txt").write_text(report, encoding="utf-8")
        record["status"] = "completed"
    except (Exception, KeyboardInterrupt) as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(output / "manifest.json", record)
    print(f"Inference results: {output}\n{report}", end="")


def train(args):
    source_path = args.resume or args.checkpoint
    _, source = source_manifest(source_path) if source_path else (None, None)
    resolve_defaults(args, source)
    args.train_noiseprint = (
        source.get("compatibility", {}).get("training", {}).get("train_noiseprint", False)
        if args.resume and source else args.init == "random"
    )
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    train_data, validation, data = load_split(
        args.train_csv, args.train_images, seed=args.seed,
        validation_fraction=args.validation_fraction, percentage=args.dataset_percentage,
    )
    model, processor, reference = load_components(
        args.model, args.init, source_path, train_noiseprint=args.train_noiseprint,
        pretrained_weights=args.pretrained_weights,
    )
    if args.attention_query_chunk_size is not None:
        set_attention_query_chunk_size(model, args.attention_query_chunk_size)
    compatibility = compatibility_state(args, processor, data)
    previous_best = resume_state(args.resume, compatibility) if args.resume else None
    run_dir = new_directory(args.output_root, args.model, args.comment)
    manifest = {
        "status": "running", "model": args.model, "model_id": MODELS[args.model],
        "model_revision": getattr(reference, "_commit_hash", None),
        "initialization": "resume" if args.resume else args.init,
        "checkpoint_source": (
            str(Path(source_path or args.pretrained_weights).expanduser().resolve())
            if source_path or args.init == "pretrained" else None
        ),
        "initial_weights_sha256": (
            sha256_file(args.pretrained_weights) if args.init == "pretrained" else None
        ),
        "comment": args.comment, "options": vars(args), "data": data,
        "compatibility": compatibility, "versions": environment_versions(),
        "source_hashes": snapshot_source(run_dir), "best": previous_best,
    }
    write_json(run_dir / "manifest.json", manifest)
    print(f"Run directory: {run_dir}", flush=True)
    try:
        training_args = TrainingArguments(
            output_dir=str(run_dir / "checkpoints"), per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_train_epochs=args.epochs, learning_rate=5e-5, logging_steps=25, fp16=args.fp16,
            save_strategy=args.save_strategy, save_steps=args.save_steps or 500,
            save_total_limit=None, save_only_model=args.save_only_model,
            remove_unused_columns=False, dataloader_num_workers=args.workers,
            seed=args.seed, report_to="none",
        )
        train_dataset = TiledSegmentationDataset(
            train_data, processor, model.config.semantic_loss_ignore_index, args.tile_size,
            random_crops=args.random_crops, global_size=args.global_train_size,
            global_probability=args.global_train_probability, seed=args.seed,
        )
        trainer = ExperimentTrainer(
            model=model, args=training_args, processing_class=processor,
            train_dataset=train_dataset, callbacks=[TrainingDatasetEpochCallback(train_dataset)],
            data_collator=make_padding_collator(processor, model.config.semantic_loss_ignore_index),
            compute_loss_func=partial(score_loss, ignore_index=model.config.semantic_loss_ignore_index),
            validation_records=validation, images_dir=args.train_images, threshold=args.threshold,
            tile_size=args.tile_size, tile_batch_size=args.tile_batch_size, tile_overlap=args.tile_overlap,
            tile_blending=args.tile_blending,
            global_sizes=args.global_sizes, global_blend=args.global_blend,
            save_best=args.save_best, retention=args.save_total_limit,
            compatibility=compatibility, inherited_best=previous_best, preloaded_checkpoint=args.resume,
        )
        trainer.loss_is_scaled_for_ga = False
        trainer.train(resume_from_checkpoint=args.resume)
        trainer.save_model(str(run_dir / "model"))
        processor.save_pretrained(run_dir / "model")
        manifest["best"] = trainer.best
        if args.save_best:
            best = verify_best(trainer.best)
            checkpoint, selection = best["path"], "best"
        else:
            checkpoint, selection = run_dir / "model", "final"
        run_inference(args, run_dir, checkpoint, selection, processor, validation, data)
        manifest["status"] = "completed"
    except (Exception, KeyboardInterrupt) as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(run_dir / "manifest.json", manifest)


def predict(args):
    source_dir, source = source_manifest(args.checkpoint)
    resolve_defaults(args, source)
    if args.run_dir:
        run_dir = Path(args.run_dir).expanduser().resolve()
        if not (run_dir / "manifest.json").is_file():
            raise ValueError("--run-dir must contain the associated manifest.json")
        association = read_json(run_dir / "manifest.json")
        checkpoint = Path(args.checkpoint).expanduser().resolve()
        best_path = (association.get("best") or {}).get("path")
        if not checkpoint.is_relative_to(run_dir) and (not best_path or checkpoint != Path(best_path).resolve()):
            raise ValueError("Checkpoint does not belong to --run-dir or its recorded best")
    elif source_dir is not None:
        run_dir = source_dir
    else:
        run_dir = new_directory(args.output_root, args.model, args.comment)
        write_json(run_dir / "manifest.json", {
            "status": "inference-only", "model": args.model,
            "checkpoint_source": str(Path(args.checkpoint).expanduser().resolve()),
            "comment": args.comment,
        })
    if args.inference in ("validation", "both") and (source or args.validation_top_errors):
        _, validation, data = load_split(
            args.train_csv, args.train_images, seed=args.seed,
            validation_fraction=args.validation_fraction, percentage=args.dataset_percentage,
        )
        if source and source.get("data"):
            original = source["data"]
            if any(data[key] != original[key] for key in (
                "fingerprint", "seed", "validation_fraction", "percentage",
                "train_ids", "validation_ids",
            )):
                raise ValueError("Validation dataset or split differs from the original run")
        if args.validation_top_errors:
            validation, args.validation_subset = select_validation_errors(
                validation, args.validation_top_errors, count=args.validation_top_n, error_rank=args.error_rank,
            )
    else:
        validation, data = None, None
    run_inference(args, run_dir, args.checkpoint, "explicit", validation=validation, data=data)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    if args.command == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
