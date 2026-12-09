"""Managed training and JSON inference hooks for the PropVal SageMaker image."""

import argparse
import json
import os
from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
import joblib
import uvicorn

from app.schemas import Batch, Property
from include.ml.evaluate import evaluate_model
from include.ml.preprocess import FEATURE_COLUMNS
from include.ml.train import train_model
import pandas as pd


def model_fn(model_dir):
    return joblib.load(Path(model_dir) / "model.joblib")


def input_fn(body, content_type):
    if content_type.split(";")[0].strip().lower() != "application/json":
        raise ValueError("Content-Type must be application/json")
    payload = json.loads(body)
    records = Batch.model_validate(payload).records if "records" in payload else [Property.model_validate(payload)]
    return pd.DataFrame([record.model_dump() for record in records], columns=FEATURE_COLUMNS)


def predict_fn(features, model):
    return {"predictions": model.predict(features).tolist()}


def output_fn(prediction, accept):
    if accept.split(";")[0].strip().lower() not in ("application/json", "*/*"):
        raise ValueError("Accept must allow application/json")
    return json.dumps(prediction, allow_nan=False)


def serve():
    model = model_fn(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @api.get("/ping")
    def ping():
        return Response(status_code=200)

    from fastapi import Request

    @api.post("/invocations")
    async def invocations(request: Request):
        body = await request.body()
        try:
            frame = input_fn(body, request.headers.get("Content-Type", ""))
            result = output_fn(predict_fn(frame, model), request.headers.get("Accept", "*/*"))
        except (ValueError, TypeError) as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        return Response(result, media_type="application/json")

    uvicorn.run(api, host="0.0.0.0", port=8080)


def train(args):
    channel = Path(os.getenv("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    hyperparameters = Path(os.getenv("SM_INPUT_CONFIG_DIR", "/opt/ml/input/config")) / "hyperparameters.json"
    options = json.loads(hyperparameters.read_text()) if hyperparameters.exists() else {}
    family = options.get("model-name", args.model_name)
    version = options.get("model-version", args.model_version)
    names = {"hist_gb": "HistGradientBoostingRegressor", "random_forest": "RandomForestRegressor"}
    model = Path(os.getenv("SM_MODEL_DIR", "/opt/ml/model")) / "model.joblib"
    train_model(channel / "training.csv", model, family, random_state=42)
    evaluate_model(model, channel / "eval_holdout.csv", model.with_name("metrics.json"),
                   model_version=version, model_family=names[family], random_state=42)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "serve"))
    parser.add_argument("--model-name", default="hist_gb", choices=("hist_gb", "random_forest"))
    parser.add_argument("--model-version", default="2.0.0")
    args = parser.parse_args()
    if args.command == "serve":
        serve()
    else:
        train(args)


if __name__ == "__main__":
    main()
