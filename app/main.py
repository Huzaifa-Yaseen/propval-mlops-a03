"""PropVal HTTP inference service."""

from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import uuid4

import boto3
from botocore.config import Config
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import pandas as pd

from app.schemas import Batch, Property
from include.ml.preprocess import FEATURE_COLUMNS
from include.ml.registry import read_champion

logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class Settings:
    model: Path
    metadata: Path
    batch_stats: Path
    audit_log: Path
    mode: str
    endpoint: str | None
    region: str | None

    @classmethod
    def from_env(cls):
        settings = cls(
            Path(os.getenv("MODEL_PATH", "artifacts/champion/model.joblib")),
            Path(os.getenv("METADATA_PATH", "artifacts/champion/metrics.json")),
            Path(os.getenv("BATCH_STATS_PATH", "artifacts/batch_stats.json")),
            Path(os.getenv("PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl")),
            os.getenv("INFERENCE_MODE", "local"),
            os.getenv("SAGEMAKER_ENDPOINT_NAME"),
            os.getenv("AWS_REGION"),
        )
        if settings.mode not in ("local", "sagemaker"):
            raise ValueError("INFERENCE_MODE must be local or sagemaker")
        if settings.mode == "sagemaker" and not (settings.endpoint and settings.region):
            raise ValueError("SAGEMAKER_ENDPOINT_NAME and AWS_REGION are required in sagemaker mode")
        return settings


class ServingState:
    def __init__(self, settings):
        self.settings = settings
        self.champion = read_champion(settings.model, settings.metadata)
        self.reload_lock = Lock()
        self.audit_lock = Lock()
        self.session = uuid4().hex
        self.runtime = None
        if settings.mode == "sagemaker":
            self.runtime = boto3.client("sagemaker-runtime", region_name=settings.region,
                                        config=Config(connect_timeout=5, read_timeout=70))

    def predict(self, rows, model):
        records = [row.model_dump() for row in rows]
        if self.runtime is None:
            return model.predict(pd.DataFrame(records, columns=FEATURE_COLUMNS)).tolist()
        try:
            result = self.runtime.invoke_endpoint(
                EndpointName=self.settings.endpoint, ContentType="application/json",
                Accept="application/json", Body=json.dumps({"records": records}).encode("utf-8"),
            )
            with result["Body"] as body:
                values = json.load(body)["predictions"]
            if len(values) != len(rows) or not all(math.isfinite(v) for v in values):
                raise ValueError("Invalid SageMaker predictions")
            return values
        except Exception as error:
            logger.exception("SageMaker invocation failed")
            raise HTTPException(502, "SageMaker inference failed") from error

    def audit(self, version, latency, count, value=None):
        event = dict(timestamp=datetime.now(timezone.utc).isoformat(), session=self.session,
                     model_version=version, latency_ms=latency, count=count)
        if value is not None:
            event["predicted_median_value"] = value
        else:
            event["batch_size"] = count
        try:
            with self.audit_lock:
                path = self.settings.audit_log
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event, allow_nan=False) + "\n")
        except OSError:
            logger.exception("Prediction audit write failed")

    def stats(self):
        count, requests, total_latency = 0, 0, 0.0
        path = self.settings.audit_log
        with self.audit_lock:
            if path.exists():
                with path.open(encoding="utf-8") as stream:
                    for line in stream:
                        try:
                            event = json.loads(line)
                        except ValueError:
                            continue
                        if event.get("session") == self.session:
                            count += event["count"]
                            total_latency += event["latency_ms"]
                            requests += 1
        try:
            batch = json.loads(self.settings.batch_stats.read_text(encoding="utf-8"))
        except FileNotFoundError:
            batch = None
        return {"total_predictions_served": count,
                "mean_response_latency_ms": round(total_latency / requests, 2) if requests else 0.0,
                "batch_stats": batch}


@asynccontextmanager
async def lifespan(application):
    try:
        application.state.serving = ServingState(Settings.from_env())
    except Exception:
        logger.exception("Unable to load champion or configure inference at startup")
        raise
    logger.info("Champion %s loaded", application.state.serving.champion[1]["model_version"])
    yield


app = FastAPI(title="PropVal Analytics", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(request, error):
    detail = [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/health")
def health():
    metadata = app.state.serving.champion[1]
    return {"status": "ok", "model_loaded": True, "model_version": metadata["model_version"]}


@app.get("/model/info")
def model_info():
    return app.state.serving.champion[1]


@app.get("/stats")
def stats():
    return app.state.serving.stats()


@app.post("/model/reload")
def reload_model():
    state = app.state.serving
    with state.reload_lock:
        previous = state.champion[1]["model_version"]
        try:
            champion = read_champion(state.settings.model, state.settings.metadata)
        except Exception as error:
            logger.exception("Champion reload failed")
            raise HTTPException(503, "Unable to load champion artifacts") from error
        state.champion = champion
        return {"previous_model_version": previous, "model_version": champion[1]["model_version"]}


def serve(rows, background_tasks, *, batch=False):
    started = perf_counter()
    state = app.state.serving
    model, metadata = state.champion
    values = [round(float(value), 4) for value in state.predict(rows, model)]
    version = metadata["model_version"]
    latency = round((perf_counter() - started) * 1000, 2)
    background_tasks.add_task(state.audit, version, latency, len(values),
                              None if batch else values[0])
    return values, dict(model_version=version, latency_ms=latency,
                        inference_source=state.settings.mode)


@app.post("/predict")
def predict(record: Property, background_tasks: BackgroundTasks):
    values, metadata = serve([record], background_tasks)
    return {"predicted_median_value": values[0], **metadata}


@app.post("/predict/batch")
def predict_batch(batch: Batch, background_tasks: BackgroundTasks):
    values, metadata = serve(batch.records, background_tasks, batch=True)
    summary = dict(count=len(values), mean=round(sum(values) / len(values), 4),
                   min=min(values), max=max(values))
    return {"predictions": values, "summary": summary, **metadata}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("API_HOST", "0.0.0.0"),
                port=int(os.getenv("API_PORT", "8000")))
