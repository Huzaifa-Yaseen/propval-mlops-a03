"""Lambda Function URL proxy for PropVal /predict."""

import base64
import binascii
import json
import os
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

FEATURES = {
    "MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude",
}


def response(status, content):
    return {"statusCode": status, "headers": {"content-type": "application/json"},
            "body": json.dumps(content)}


def lambda_handler(event, context):
    try:
        raw = event.get("body") or ""
        if event.get("isBase64Encoded"):
            raw = base64.b64decode(raw, validate=True).decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return response(400, {"error": "Request body must be a JSON object"})
    except (ValueError, TypeError, binascii.Error):
        return response(400, {"error": "Request body must be a JSON object"})

    missing = sorted(FEATURES - data.keys())
    if missing:
        return response(400, {"error": "Missing required features", "missing": missing})
    endpoint = os.getenv("EC2_API_URL")
    if not endpoint:
        return response(500, {"error": "EC2_API_URL is not configured"})
    request = Request(f"{endpoint.rstrip('/')}/predict", method="POST",
                      headers={"Content-Type": "application/json"}, data=json.dumps(data).encode())
    started = perf_counter()
    try:
        try:
            with urlopen(request, timeout=75) as result:
                status, content = result.status, json.load(result)
        except HTTPError as error:
            with error:
                status, content = error.code, json.load(error)
    except (URLError, TimeoutError, ValueError) as error:
        print(json.dumps({"status": 502, "ec2_round_trip_ms": round((perf_counter() - started) * 1000, 2),
                          "upstream_error": type(error).__name__}))
        return response(502, {"error": "FastAPI upstream request failed"})
    latency = round((perf_counter() - started) * 1000, 2)
    print(json.dumps({"status": status, "ec2_round_trip_ms": latency}))
    return response(status, {**content, "proxy_round_trip_latency_ms": latency})
