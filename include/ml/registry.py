"""Read and update the shared champion and write JSON artifacts atomically."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import joblib
from filelock import FileLock


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        write(temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda temp: temp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    ))


@contextmanager
def champion_lock(metadata_path):
    metadata_path = Path(metadata_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(metadata_path) + ".lock", timeout=30):
        yield


def read_champion(model_path, metadata_path):
    with champion_lock(metadata_path):
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        model = joblib.load(model_path)
        if list(model.feature_names_in_) != metadata["feature_names"]:
            raise ValueError("Champion model features differ from champion metadata")
        return model, metadata


def publish_champion(model_path, metadata_path, source_model, metadata):
    atomic_write(model_path, lambda temp: shutil.copyfile(source_model, temp))
    write_json(metadata_path, metadata)
