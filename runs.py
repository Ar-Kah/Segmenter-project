import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path


SOURCE_DIR = Path(__file__).resolve().parent


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def new_directory(parent, model, comment=None):
    slug = None
    if comment is not None:
        slug = re.sub(r"[^a-z0-9]+", "-", comment.lower()).strip("-")[:48].strip("-")
        if not slug:
            raise ValueError("comment must contain at least one ASCII letter or digit")
    parent = Path(parent).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S_UTC")
    name = "-".join(part for part in (timestamp, model, slug, uuid.uuid4().hex[:8]) if part)
    directory = parent / name
    directory.mkdir()
    return directory


def snapshot_source(run_dir):
    destination = Path(run_dir) / "source"
    destination.mkdir()
    hashes = {}
    for source in sorted(SOURCE_DIR.glob("*.py")):
        target = destination / source.name
        shutil.copy2(source, target)
        hashes[source.name] = sha256_file(target)
    return hashes


def environment_versions():
    result = {"python": sys.version}
    for package in (
        "torch", "torchvision", "transformers", "accelerate", "datasets", "numpy",
        "Pillow", "matplotlib", "timm", "yacs", "safetensors",
    ):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "not installed"
    return result
