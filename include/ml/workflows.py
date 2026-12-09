"""Filesystem operations shared by the TaskFlow DAGs and local verification."""

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd

from include.ml.evaluate import evaluate_model
from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe
from include.ml.registry import atomic_write, champion_lock, publish_champion, read_champion, write_json
from include.ml.train import train_model

ROOT = Path(os.getenv("PROPVAL_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
MODEL = ARTIFACTS / "champion/model.joblib"
METADATA = ARTIFACTS / "champion/metrics.json"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def run_directory(workflow, run_id):
    digest = hashlib.sha256(run_id.encode()).hexdigest()[:16]
    return ARTIFACTS / "runs" / workflow / digest


def prepare_training(output):
    frames = [pd.read_csv(DATA / name) for name in ("baseline_train.csv", "new_batch.csv")]
    for frame in frames:
        validate_dataframe(frame)
    combined = pd.concat(frames, ignore_index=True)
    atomic_write(output, lambda path: combined.to_csv(path, index=False))
    print(f"Validated {len(combined):,} training rows; wrote {output}")
    return str(output)


def train_candidate(data_path, model_name):
    output = Path(data_path).with_name(f"{model_name}.joblib")
    train_model(data_path, output, model_name)
    return str(output)


def evaluate_candidate(model_path, model_family):
    metrics = evaluate_model(
        model_path, DATA / "eval_holdout.csv", model_family=model_family,
        metrics_path=Path(model_path).with_suffix(".json"), model_version="candidate",
    )
    return {"model_path": model_path, **metrics}


def comparison(candidates):
    current = json.loads(METADATA.read_text(encoding="utf-8"))
    best = max(candidates, key=lambda candidate: (candidate["r2"], -candidate["rmse"]))
    r2 = Decimal(str(best["r2"]))
    delta = r2 - Decimal(str(current["r2"]))
    qualifies = r2 >= Decimal("0.78") and delta >= Decimal("0.005")
    print(f"Champion R²={current['r2']:.4f}; best {best['model_family']} R²={r2}; delta={delta}")
    return best, current, qualifies


def promote(candidates):
    with champion_lock(METADATA):
        best, current, qualifies = comparison(candidates)
        if not qualifies:
            return current["model_version"]
        old_version = current["model_version"]
        archive = ARTIFACTS / "archive" / f"v{old_version}"
        archive.mkdir(parents=True, exist_ok=True)
        atomic_write(archive / MODEL.name, lambda temp: shutil.copyfile(MODEL, temp))
        write_json(archive / METADATA.name, current)
        metadata = {key: value for key, value in best.items() if key != "model_path"}
        metadata.update(model_version=f"{int(old_version.split('.')[0]) + 1}.0.0",
                        promoted_at=utc_now(), previous_version=old_version)
        try:
            publish_champion(MODEL, METADATA, best["model_path"], metadata)
        except Exception:
            publish_champion(MODEL, METADATA, archive / MODEL.name, current)
            raise
        print(f"Archived {old_version} and promoted {metadata['model_family']} to {metadata['model_version']}")
        return metadata["model_version"]


def scoring_inputs():
    csv = DATA / "incoming_scoring.csv"
    for required in (csv, MODEL, METADATA):
        if not required.is_file():
            raise FileNotFoundError(f"Required batch input missing: {required}")
    validate_dataframe(pd.read_csv(csv), require_target=False)
    with champion_lock(METADATA):
        metadata = json.loads(METADATA.read_text(encoding="utf-8"))
        if metadata["feature_names"] != FEATURE_COLUMNS or not metadata["model_version"]:
            raise ValueError("Champion metadata does not match the expected scoring schema")
    return str(csv)


def score_batch(csv, output):
    frame = pd.read_csv(csv)
    validate_dataframe(frame, require_target=False)
    model, metadata = read_champion(MODEL, METADATA)
    frame["prediction"] = model.predict(frame[FEATURE_COLUMNS])
    frame["model_version"] = metadata["model_version"]
    frame["scored_at"] = utc_now()
    atomic_write(output, lambda path: frame.to_csv(path, index=False))
    return str(output)


def save_predictions(path, run_id):
    digest = Path(path).parent.name
    safe_run = "".join(c if c.isalnum() or c in "-_" else "_" for c in run_id)[:75]
    output = ARTIFACTS / "predictions" / f"batch_{safe_run}_{digest}.csv"
    atomic_write(output, lambda temp: shutil.copyfile(path, temp))
    print(f"Saved batch predictions to {output}")
    return str(output)


def monitoring_stats(path):
    frame = pd.read_csv(path)
    values = frame["prediction"]
    summary = {
        "record_count": len(frame),
        "mean_prediction": round(float(values.mean()), 4),
        "min_prediction": round(float(values.min()), 4),
        "max_prediction": round(float(values.max()), 4),
        "extreme_prediction_count": int(((values < 0.5) | (values > 5.0)).sum()),
        "model_version": str(frame["model_version"].iat[0]),
        "generated_at": utc_now(),
    }
    write_json(ARTIFACTS / "batch_stats.json", summary)
    print(summary)
    return summary
