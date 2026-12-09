"""Shared project paths and deterministic staging names."""

import hashlib
import os
from pathlib import Path

ROOT = Path(os.getenv("PROPVAL_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
MODEL = ARTIFACTS / "champion/model.joblib"
METADATA = ARTIFACTS / "champion/metrics.json"


def run_directory(workflow, run_id):
    digest = hashlib.sha256(run_id.encode()).hexdigest()[:16]
    return ARTIFACTS / "runs" / workflow / digest
