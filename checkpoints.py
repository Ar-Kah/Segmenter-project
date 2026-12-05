import math
import shutil
from pathlib import Path

from transformers import Trainer, TrainerCallback

if __package__:
    from .runs import read_json, sha256_file, write_json
    from .utils import evaluate_competition_score
else:
    from runs import read_json, sha256_file, write_json
    from utils import evaluate_competition_score


def weights_file(checkpoint):
    directory = Path(checkpoint)
    for name in ("model.safetensors", "pytorch_model.bin"):
        path = directory / name
        if path.is_file():
            return path
    raise ValueError(f"No supported model weights in {directory}")


def verify_best(best):
    if not isinstance(best, dict) or set(("path", "score", "step", "weights_sha256")) - best.keys():
        raise ValueError("Best-checkpoint history is missing or incomplete")
    if not math.isfinite(float(best["score"])) or int(best["step"]) < 0:
        raise ValueError("Best-checkpoint history contains an invalid score or step")
    if sha256_file(weights_file(best["path"])) != best["weights_sha256"]:
        raise ValueError("Best checkpoint weights do not match recorded history")
    return best


def resume_state(checkpoint, expected):
    checkpoint = Path(checkpoint).resolve()
    for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "v2_state.json"):
        if not (checkpoint / name).is_file():
            raise ValueError(f"Cannot resume: {checkpoint / name} is missing; use weights-only initialization")
    weights_file(checkpoint)
    state = read_json(checkpoint / "v2_state.json")
    if state.get("compatibility") != expected:
        raise ValueError("Resume dataset, split, model, processor, or training settings differ from the original run")
    if expected["training"]["save_best"]:
        verify_best(state.get("best"))
    return state.get("best")


class TrainingDatasetEpochCallback(TrainerCallback):
    def __init__(self, dataset):
        self.dataset = dataset

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.dataset.set_epoch(int(state.epoch or 0))


class ExperimentTrainer(Trainer):
    def __init__(self, *args, validation_records, images_dir, threshold, tile_size, tile_overlap, tile_blending,
                 tile_batch_size, save_best, retention, compatibility, inherited_best=None,
                 preloaded_checkpoint=None, global_sizes=None, global_blend="mean", **kwargs):
        super().__init__(*args, **kwargs)
        self.validation_records = validation_records
        self.images_dir = images_dir
        self.threshold = threshold
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.tile_blending = tile_blending
        self.tile_batch_size = tile_batch_size
        self.global_sizes = global_sizes
        self.global_blend = global_blend
        self.save_best = save_best
        self.retention = retention
        self.compatibility = compatibility
        self.best = inherited_best
        self.preloaded_checkpoint = Path(preloaded_checkpoint).resolve() if preloaded_checkpoint else None

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        # We load and verify the model before restoring Trainer state.
        if self.preloaded_checkpoint != Path(resume_from_checkpoint).resolve():
            raise ValueError("Trainer can only resume from the verified, preloaded checkpoint")
        if model is not None and model is not self.model:
            raise ValueError("Trainer attempted to resume a different model")

    def _save_checkpoint(self, model, trial):
        score = None
        if self.save_best:
            metrics = evaluate_competition_score(
                self, self.processing_class, self.validation_records, self.images_dir,
                threshold=self.threshold, tile_size=self.tile_size,
                tile_batch_size=self.tile_batch_size, tile_overlap=self.tile_overlap,
                tile_blending=self.tile_blending,
                global_sizes=self.global_sizes, global_blend=self.global_blend,
            )
            score = metrics["score"]
            if not math.isfinite(score):
                raise ValueError("Validation score is not finite")
        super()._save_checkpoint(model, trial)
        checkpoint = Path(self._get_output_dir(trial=trial)) / f"checkpoint-{self.state.global_step}"
        if self.save_best and (self.best is None or score > self.best["score"]):
            self.best = {
                "path": str(checkpoint.resolve()), "score": score,
                "step": self.state.global_step,
                "weights_sha256": sha256_file(weights_file(checkpoint)),
            }
        write_json(checkpoint / "v2_state.json", {
            "compatibility": self.compatibility, "best": self.best,
        })
        if self.retention is not None:
            self._prune_checkpoints(checkpoint)

    def _prune_checkpoints(self, latest):
        root = Path(self.args.output_dir).resolve()
        checkpoints = sorted(
            (path for path in root.glob("checkpoint-*") if path.is_dir() and path.name[11:].isdigit()),
            key=lambda path: int(path.name[11:]),
        )
        protected = {latest.resolve()}
        if self.best is not None:
            protected.add(Path(self.best["path"]).resolve())
        while len(checkpoints) > self.retention:
            removable = next((path for path in checkpoints if path.resolve() not in protected), None)
            if removable is None:
                break
            shutil.rmtree(removable)
            checkpoints.remove(removable)
