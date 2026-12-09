"""Generate deterministic input data and the Champion 1.0.0 artifacts."""

from pathlib import Path
from tempfile import TemporaryDirectory

from include.ml.evaluate import evaluate_model
from include.ml.load_data import export_and_partition_data
from include.ml.registry import champion_lock, publish_champion
from include.ml.train import train_model


def main():
    model = Path("artifacts/champion/model.joblib")
    metrics = model.with_name("metrics.json")
    if model.exists() or metrics.exists():
        raise SystemExit("Champion artifacts already exist. Move them before bootstrapping again.")
    paths = export_and_partition_data()
    with TemporaryDirectory() as temp:
        candidate = Path(temp) / "model.joblib"
        train_model(paths["baseline_train"], candidate)
        metadata = evaluate_model(candidate, paths["eval_holdout"])
        metadata["promoted_at"] = metadata["trained_at"]
        with champion_lock(metrics):
            publish_champion(model, metrics, candidate, metadata)


if __name__ == "__main__":
    main()
