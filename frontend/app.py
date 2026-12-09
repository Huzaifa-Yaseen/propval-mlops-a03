"""Streamlit client for the PropVal HTTP API."""

import os

import httpx
import streamlit as st

BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
DEFAULTS = {
    "MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.9841, "AveBedrms": 1.0238,
    "Population": 322.0, "AveOccup": 2.5556, "Latitude": 37.88, "Longitude": -122.23,
}


def call(method, endpoint, payload=None):
    try:
        response = httpx.request(method, f"{BASE_URL}{endpoint}", json=payload, timeout=75)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as error:
        detail = error.response.json().get("detail", error.response.reason_phrase)
        if isinstance(detail, list):
            detail = "; ".join(f"{entry['loc'][-1]}: {entry['msg']}" for entry in detail)
        st.error(f"HTTP {error.response.status_code} · {detail}")
    except (httpx.RequestError, ValueError) as error:
        st.error(f"Could not read the API response: {error}")
    return None


st.set_page_config(page_title="PropVal Analytics", layout="centered")
st.title("PropVal Analytics")
st.subheader("California housing valuation")
with st.form("property"):
    left, right = st.columns(2)
    record = {}
    for index, (field, value) in enumerate(DEFAULTS.items()):
        column = left if index % 2 == 0 else right
        record[field] = column.number_input(field, value=value, step=0.01, format="%.4f")
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    result = call("POST", "/predict", record)
    if result:
        st.success(
            f"Estimated median value: ${result['predicted_median_value'] * 100_000:,.0f} · "
            f"Model {result['model_version']} · {result['latency_ms']:.2f} ms"
        )

st.subheader("Model & Batch Stats")
reload_column, refresh_column = st.columns(2)
if reload_column.button("Reload Champion Model"):
    result = call("POST", "/model/reload")
    if result:
        st.success(f"Reloaded champion {result['previous_model_version']} → {result['model_version']}")
refresh_column.button("Refresh Stats")
model = call("GET", "/model/info")
stats = call("GET", "/stats")
if model:
    st.write(f"Champion {model['model_version']} · {model['model_family']} · R² {model['r2']:.4f}")
if stats:
    a, b = st.columns(2)
    a.metric("Predictions served", stats["total_predictions_served"])
    b.metric("Mean API latency", f"{stats['mean_response_latency_ms']:.2f} ms")
    if stats["batch_stats"]:
        batch = stats["batch_stats"]
        st.write(f"Latest Airflow batch · {batch['record_count']:,} rows · model {batch['model_version']}")
        st.json(batch, expanded=False)
    else:
        st.info("Batch scoring has not run yet.")
