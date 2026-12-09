"""Verify all six endpoints against a running FastAPI service."""

import argparse
import json
from pathlib import Path
from time import perf_counter, sleep

import httpx

SAMPLE = dict(MedInc=8.3252, HouseAge=41, AveRooms=6.9841, AveBedrms=1.0238,
              Population=322, AveOccup=2.5556, Latitude=37.88, Longitude=-122.23)
RECORDS = [SAMPLE, {**SAMPLE, "MedInc": 4.5}, {**SAMPLE, "MedInc": 2.75, "HouseAge": 32}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--expect-source", choices=("local", "sagemaker"))
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    results = []

    def check(client, method, path, label, expected, predicate, payload=None):
        started = perf_counter()
        actual = None
        try:
            response = client.request(method, path, json=payload)
            latency = round((perf_counter() - started) * 1000, 2)
            actual = response.status_code
            body = response.json()
            passed = actual == expected and predicate(body)
            detail = "" if passed else str(body)[:200]
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            latency = round((perf_counter() - started) * 1000, 2)
            passed, detail, body = False, str(error), {}
        results.append(dict(endpoint=path, method=method, test=label, expected=expected,
                            actual=actual, latency_ms=latency, passed=passed))
        print(f"{'PASS' if passed else 'FAIL'} {method:4} {path:15} {actual!s:>4} "
              f"{latency:>8.2f} ms  {label} {detail}")
        return body if passed else {}

    with httpx.Client(base_url=args.base_url, timeout=80, trust_env=False) as client:
        check(client, "GET", "/health", "readiness", 200,
              lambda b: b["status"] == "ok" and b["model_loaded"] is True)
        metadata = check(client, "GET", "/model/info", "champion metrics", 200,
                         lambda b: all(k in b for k in ("rmse", "mae", "r2", "model_version", "promoted_at")))
        for index, record in enumerate(RECORDS, 1):
            check(client, "POST", "/predict", f"valid record {index}", 200,
                  lambda b: set(b) == {"predicted_median_value", "model_version", "latency_ms", "inference_source"}
                  and b["model_version"] == metadata.get("model_version")
                  and (args.expect_source is None or b["inference_source"] == args.expect_source),
                  record)
        check(client, "POST", "/predict", "MedInc=0", 422, lambda b: bool(b["detail"]),
              {**SAMPLE, "MedInc": 0})
        check(client, "POST", "/predict/batch", "three properties", 200,
              lambda b: len(b["predictions"]) == b["summary"]["count"] == 3
              and b["summary"]["min"] == min(b["predictions"])
              and b["summary"]["max"] == max(b["predictions"]), {"records": RECORDS})
        sleep(0.25)
        check(client, "GET", "/stats", "audit and batch fields", 200,
              lambda b: b["total_predictions_served"] >= 6 and "batch_stats" in b
              and b["mean_response_latency_ms"] >= 0)
        check(client, "POST", "/model/reload", "live reload", 200,
              lambda b: b["previous_model_version"] == metadata.get("model_version")
              and bool(b["model_version"]))

    passed = sum(result["passed"] for result in results)
    print(f"\n{passed}/{len(results)} checks passed")
    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
