import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file
from transformers.feature_extraction_utils import BatchFeature


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / "TruFor" / "TruFor_train_test"
DEFAULT_WEIGHTS = ROOT / "weights" / "trufor.pth.tar"


def source_dir():
    path = Path(os.environ.get("TRUFOR_SOURCE", DEFAULT_SOURCE)).expanduser().resolve()
    if not (path / "lib" / "config" / "trufor_ph3.yaml").is_file():
        raise FileNotFoundError(
            f"Official TruFor source not found at {path}; set TRUFOR_SOURCE to TruFor_train_test"
        )
    return path


def source_fingerprint():
    root = source_dir()
    digest = hashlib.sha256()
    paths = sorted((root / "lib").rglob("*.py")) + [root / "lib/config/trufor_ph3.yaml"]
    for path in paths:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class TruForProcessor:
    model_input_names = ["pixel_values"]

    def to_dict(self):
        return {"type": "TruForProcessor", "rgb_divisor": 256.0}

    def save_pretrained(self, directory):
        path = Path(directory) / "preprocessor_config.json"
        path.write_text(json.dumps(self.to_dict(), sort_keys=True) + "\n", encoding="utf-8")

    def __call__(self, *, images, segmentation_maps=None, return_tensors=None, **kwargs):
        if not isinstance(images, (list, tuple)):
            images = [images]
        pixels = [np.asarray(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 256.0
                  for image in images]
        result = {"pixel_values": pixels}
        if segmentation_maps is not None:
            result["labels"] = [np.asarray(mask, dtype=np.int64) for mask in segmentation_maps]
        return BatchFeature(result, tensor_type=return_tensors)


class TruForModel(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network
        self.config = SimpleNamespace(semantic_loss_ignore_index=255)

    def forward(self, pixel_values):
        logits, _, _, _ = self.network(pixel_values)
        return SimpleNamespace(logits=logits)


def set_attention_query_chunk_size(model, chunk_size):
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError("Attention query chunk size must be a positive integer")
    from lib.models.cmx.encoders.dual_segformer import Attention

    modules = [module for module in model.modules() if isinstance(module, Attention)]
    if not modules or any(not hasattr(module, "query_chunk_size") for module in modules):
        raise RuntimeError(
            "The loaded TruFor source does not support query chunking; "
            "use the workflow's updated TruFor source"
        )
    for module in modules:
        module.query_chunk_size = chunk_size


def create_model(*, train_noiseprint=False):
    root = source_dir()
    existing = sys.modules.get("lib")
    if existing is not None and not Path(existing.__file__).resolve().is_relative_to(root):
        raise RuntimeError("An unrelated 'lib' package is already loaded; start a fresh process")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from lib.config import config
    from lib.utils import get_model

    cfg = config.clone()
    cfg.defrost()
    cfg.merge_from_file(str(root / "lib/config/trufor_ph3.yaml"))
    cfg.MODEL.PRETRAINED = ""
    cfg.MODEL.EXTRA.NP_WEIGHTS = ""
    cfg.MODEL.EXTRA.FIX_MODULES = ["conf_head"] + ([] if train_noiseprint else ["NP++"])
    cfg.freeze()
    network = get_model(cfg)
    for parameter in network.detection.parameters():
        parameter.requires_grad = False
    return TruForModel(network)


def load_weights(model, path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"TruFor checkpoint not found: {path}")
    if path.suffix == ".safetensors":
        model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    else:
        # Official checkpoint contains numpy scalar metadata in addition to tensors.
        with torch.serialization.safe_globals([
            np.core.multiarray.scalar, np.dtype,
            type(np.dtype("float64")), type(np.dtype("float32")), type(np.dtype("int64")),
        ]):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict):
            raise ValueError(f"Expected an official TruFor checkpoint with state_dict: {path}")
        model.network.load_state_dict(checkpoint["state_dict"], strict=True)


def load_components(initialization, checkpoint=None, *, train_noiseprint=False, pretrained_weights=DEFAULT_WEIGHTS):
    model = create_model(train_noiseprint=train_noiseprint)
    if checkpoint:
        load_weights(model, checkpoint)
    elif initialization == "pretrained":
        load_weights(model, pretrained_weights)
    elif initialization != "random":
        raise ValueError("A valid initialization mode or checkpoint is required")
    return model, TruForProcessor(), SimpleNamespace(_commit_hash=source_fingerprint())
