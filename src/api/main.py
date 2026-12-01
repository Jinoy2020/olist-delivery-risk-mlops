
import os
import sqlite3
import time
import httpx
import json
import mlflow
import mlflow.sklearn
import pandas as pd

from threading import Lock

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
)
from fastapi.responses import (
    HTMLResponse,
    FileResponse,
    Response,
)
from pydantic import BaseModel, Field

from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

from src.monitoring.storage import (
    DRIFT_ALERT_PATH,
    DRIFT_REPORT_PATH,
)

from src.monitoring.prediction_logger import (
    DB_PATH,
    log_prediction,
)

from src.monitoring.performance_logger import (
    log_request_metric,
    log_performance_alert,
)


MODEL_NAME = "olist-delivery-risk-classifier"
MODEL_VERSION = "1"

FEAST_SERVER_URL = os.getenv(
    "FEAST_SERVER_URL",
    "http://127.0.0.1:6566"
)

FEAST_FEATURES = [
    "olist_order_live_features:purchase_month",
    "olist_order_live_features:purchase_day_of_week",
    "olist_order_live_features:purchase_hour",
    "olist_order_live_features:estimated_lead_days",
    "olist_order_live_features:item_count",
    "olist_order_live_features:total_price",
    "olist_order_live_features:total_freight_value",
    "olist_order_live_features:customer_state",
]


# --------------------------------------------------
# Model Loading
# --------------------------------------------------

MODEL_PATH = os.getenv("MODEL_PATH")

if MODEL_PATH:
    model = mlflow.sklearn.load_model(MODEL_PATH)
else:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}/{MODEL_VERSION}"
    )


app = FastAPI(
    title="Olist Delivery Risk API",
    description="Predict whether an Olist order will be delayed.",
    version="1.0.0",
)


# --------------------------------------------------
# API Performance Monitoring
# --------------------------------------------------

request_metrics = {
    "total_requests": 0,
    "successful_requests": 0,
    "error_requests": 0,
    "total_response_time_ms": 0.0,
    "min_response_time_ms": None,
    "max_response_time_ms": 0.0,
}

metrics_lock = Lock()


# --------------------------------------------------
# Prometheus Metrics
# --------------------------------------------------

PROM_REQUEST_COUNT = Counter(
    "olist_api_requests_total",
    "Total number of API requests",
    ["method", "endpoint", "status_code"],
)

PROM_REQUEST_LATENCY = Histogram(
    "olist_api_request_duration_seconds",
    "API request duration in seconds",
    ["method", "endpoint"],
)


# --------------------------------------------------
# API Request Middleware
# --------------------------------------------------

@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start_time = time.perf_counter()

    try:
        response = await call_next(request)

    except Exception:
        response_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        endpoint = getattr(
            request.scope.get("route"),
            "path",
            "unmatched",
        )

        with metrics_lock:
            request_metrics["total_requests"] += 1
            request_metrics["error_requests"] += 1
            request_metrics["total_response_time_ms"] += response_time_ms

        # Record failed requests in Prometheus.
        if request.url.path != "/metrics":
            PROM_REQUEST_COUNT.labels(
                method=request.method,
                endpoint=endpoint,
                status_code="500",
            ).inc()

            PROM_REQUEST_LATENCY.labels(
                method=request.method,
                endpoint=endpoint,
            ).observe(response_time_ms / 1000)

        log_request_metric(
            request.method,
            request.url.path,
            500,
            response_time_ms
        )

        log_performance_alert(
            "HTTP_ERROR",
            "Unhandled API exception detected",
            request.url.path,
            response_time_ms,
            500
        )

        raise

    response_time_ms = (
        time.perf_counter() - start_time
    ) * 1000

    endpoint = getattr(
        request.scope.get("route"),
        "path",
        "unmatched",
    )

    # Record successful and HTTP-error responses in Prometheus.
    # Exclude /metrics to avoid counting Prometheus scrapes.
    if request.url.path != "/metrics":
        PROM_REQUEST_COUNT.labels(
            method=request.method,
            endpoint=endpoint,
            status_code=str(response.status_code),
        ).inc()

        PROM_REQUEST_LATENCY.labels(
            method=request.method,
            endpoint=endpoint,
        ).observe(response_time_ms / 1000)

    # Preserve existing in-memory monitoring.
    with metrics_lock:
        request_metrics["total_requests"] += 1
        request_metrics["total_response_time_ms"] += response_time_ms

        if response.status_code < 400:
            request_metrics["successful_requests"] += 1
        else:
            request_metrics["error_requests"] += 1

        current_min = request_metrics["min_response_time_ms"]

        if current_min is None or response_time_ms < current_min:
            request_metrics["min_response_time_ms"] = response_time_ms

        request_metrics["max_response_time_ms"] = max(
            request_metrics["max_response_time_ms"],
            response_time_ms,
        )

    # Preserve existing SQLite request history.
    log_request_metric(
        request.method,
        request.url.path,
        response.status_code,
        response_time_ms
    )

    if response.status_code >= 400:
        log_performance_alert(
            "HTTP_ERROR",
            f"HTTP {response.status_code} error detected",
            request.url.path,
            response_time_ms,
            response.status_code
        )

    if response_time_ms > 500:
        log_performance_alert(
            "HIGH_LATENCY",
            "API response time exceeded 500 ms",
            request.url.path,
            response_time_ms,
            response.status_code
        )

    response.headers["X-Response-Time-MS"] = str(
        round(response_time_ms, 2)
    )

    return response


# --------------------------------------------------
# Prometheus Metrics Endpoint
# --------------------------------------------------

@app.get("/metrics", include_in_schema=False)
def prometheus_metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


# --------------------------------------------------
# Request Schema
# --------------------------------------------------

class OrderFeatures(BaseModel):
    purchase_month: int = Field(ge=1, le=12)
    purchase_day_of_week: int = Field(ge=0, le=6)
    purchase_hour: int = Field(ge=0, le=23)
    estimated_lead_days: float = Field(gt=0)
    item_count: int = Field(ge=1)
    total_price: float = Field(ge=0)
    total_freight_value: float = Field(ge=0)
    customer_state: str = Field(min_length=2, max_length=2)


# --------------------------------------------------
# Feast Feature Retrieval
# --------------------------------------------------

def get_features_from_feast(order_id: str) -> dict:
    payload = {
        "entities": {
            "order_id": [order_id]
        },
        "features": FEAST_FEATURES,
    }

    try:
        response = httpx.post(
            f"{FEAST_SERVER_URL}/get-online-features",
            json=payload,
            timeout=10.0,
        )
        response.raise_for_status()

    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=503,
            detail="Unable to connect to Feast feature server.",
        ) from exc

    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail="Feast feature server returned an error.",
        ) from exc

    result = response.json()
    feature_names = result["metadata"]["feature_names"]

    features = {}

    for name, item in zip(feature_names, result["results"]):
        if name == "order_id":
            continue

        if not item["statuses"] or item["statuses"][0] != "PRESENT":
            raise HTTPException(
                status_code=404,
                detail=f"Feature '{name}' is missing for order '{order_id}'.",
            )

        features[name] = item["values"][0]

    return features


# --------------------------------------------------
# Feast-Based Prediction
# --------------------------------------------------

@app.post("/predict-with-feast/{order_id}")
def predict_with_feast(order_id: str, request: Request):
    try:
        features = get_features_from_feast(order_id)

        order = OrderFeatures(**features)

        input_data = pd.DataFrame([order.model_dump()])

        prediction = int(model.predict(input_data)[0])
        probabilities = model.predict_proba(input_data)[0]

        delay_probability = float(probabilities[1])

        traffic_source = request.headers.get(
            "X-Traffic-Source",
            "unknown"
        ).lower()

        if traffic_source not in {"test", "production"}:
            traffic_source = "unknown"

        log_prediction(
            input_features=order.model_dump(),
            prediction=prediction,
            delay_probability=delay_probability,
            model_name=MODEL_NAME,
            order_id=order_id,
            model_version=MODEL_VERSION,
            traffic_source=traffic_source,
        )

        return {
            "order_id": order_id,
            "is_delayed": prediction,
            "prediction": (
                "Delayed" if prediction == 1 else "On Time"
            ),
            "delay_probability": round(delay_probability, 4),
            "features_source": "Feast",
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Feast-based prediction failed: {str(exc)}",
        ) from exc


# --------------------------------------------------
# Root Endpoint
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "Olist Delivery Risk API is running",
        "model": MODEL_NAME,
        "version": MODEL_VERSION,
    }


# --------------------------------------------------
# Health Check
# --------------------------------------------------

@app.get("/health")
def health():
    start_time = time.perf_counter()

    model_loaded = model is not None
    database_connected = False

    try:
        with sqlite3.connect(DB_PATH, timeout=3) as connection:
            connection.execute("SELECT 1")
            database_connected = True

    except sqlite3.Error:
        database_connected = False

    response_time_ms = (
        time.perf_counter() - start_time
    ) * 1000

    is_healthy = model_loaded and database_connected

    return {
        "status": "healthy" if is_healthy else "unhealthy",
        "model_loaded": model_loaded,
        "database_connected": database_connected,
        "health_check_response_time_ms": round(response_time_ms, 2),
    }


# --------------------------------------------------
# Existing JSON Monitoring Metrics
# --------------------------------------------------

@app.get("/monitoring/metrics")
def get_monitoring_metrics():
    with metrics_lock:
        total = request_metrics["total_requests"]

        average_response_time = (
            request_metrics["total_response_time_ms"] / total
            if total > 0 else 0.0
        )

        return {
            "total_requests": total,
            "successful_requests": request_metrics["successful_requests"],
            "error_requests": request_metrics["error_requests"],
            "error_rate": (
                request_metrics["error_requests"] / total
                if total > 0 else 0.0
            ),
            "average_response_time_ms": round(
                average_response_time, 2
            ),
            "min_response_time_ms": (
                round(request_metrics["min_response_time_ms"], 2)
                if request_metrics["min_response_time_ms"] is not None
                else None
            ),
            "max_response_time_ms": round(
                request_metrics["max_response_time_ms"], 2
            ),
        }


# --------------------------------------------------
# Existing SQLite Metrics History
# --------------------------------------------------

@app.get("/monitoring/metrics/history")
def get_metrics_history(
    limit: int = Query(default=500, ge=1, le=5000)
):
    try:
        with sqlite3.connect(DB_PATH, timeout=5) as connection:
            connection.row_factory = sqlite3.Row

            rows = connection.execute(
                """
                SELECT timestamp, method, path, status_code, response_time_ms
                FROM api_request_metrics
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return {
            "total_returned": len(rows),
            "metrics": [
                {
                    "timestamp": row["timestamp"],
                    "method": row["method"],
                    "path": row["path"],
                    "status_code": row["status_code"],
                    "response_time_ms": row["response_time_ms"],
                }
                for row in reversed(rows)
            ],
        }

    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve API performance history.",
        ) from exc


# --------------------------------------------------
# Performance Alerts
# --------------------------------------------------

@app.get("/monitoring/alerts")
def get_performance_alerts(
    limit: int = Query(default=100, ge=1, le=1000)
):
    try:
        with sqlite3.connect(DB_PATH, timeout=5) as connection:
            connection.row_factory = sqlite3.Row

            rows = connection.execute(
                """
                SELECT id, timestamp, alert_type, message,
                       endpoint, response_time_ms, status_code
                FROM api_performance_alerts
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return {
            "total_returned": len(rows),
            "alerts": [
                {
                    "id": row["id"],
                    "timestamp": row["timestamp"],
                    "alert_type": row["alert_type"],
                    "message": row["message"],
                    "endpoint": row["endpoint"],
                    "response_time_ms": row["response_time_ms"],
                    "status_code": row["status_code"],
                }
                for row in rows
            ],
        }

    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve API performance alerts.",
        ) from exc


# --------------------------------------------------
# Prediction Monitoring
# --------------------------------------------------

@app.get("/monitoring/predictions")
def get_monitoring_predictions(
    limit: int = Query(default=100, ge=1, le=1000),
    traffic_source: str | None = None,
):
    try:
        with sqlite3.connect(DB_PATH) as connection:
            connection.row_factory = sqlite3.Row

            query = """
                SELECT timestamp, order_id, input_features, prediction,
                       delay_probability, model_name, model_version,
                       traffic_source
                FROM predictions
            """

            params = []

            if traffic_source is not None:
                if traffic_source not in {"test", "production", "unknown"}:
                    raise HTTPException(
                        status_code=400,
                        detail="Invalid traffic_source filter.",
                    )

                query += " WHERE traffic_source = ?"
                params.append(traffic_source)

            query += " ORDER BY timestamp DESC LIMIT ?"
            params.append(limit)

            rows = connection.execute(query, params).fetchall()

        return {
            "total_returned": len(rows),
            "predictions": [
                {
                    "timestamp": row["timestamp"],
                    "order_id": row["order_id"],
                    "input_features": json.loads(
                        row["input_features"]
                    ),
                    "prediction": row["prediction"],
                    "delay_probability": row["delay_probability"],
                    "model_name": row["model_name"],
                    "model_version": row["model_version"],
                    "traffic_source": row["traffic_source"],
                }
                for row in rows
            ],
        }

    except HTTPException:
        raise

    except (sqlite3.Error, ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve monitoring predictions.",
        ) from exc


# --------------------------------------------------
# Drift Monitoring Status
# --------------------------------------------------

@app.get("/monitoring/drift")
def get_drift_status():
    if not DRIFT_ALERT_PATH.exists():
        return {
            "overall_status": "NOT_AVAILABLE",
            "message": "No drift monitoring analysis is available yet.",
            "last_successful_analysis": None,
        }

    try:
        with open(DRIFT_ALERT_PATH, "r", encoding="utf-8") as file:
            status = json.load(file)

        return status

    except (json.JSONDecodeError, OSError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve drift monitoring status.",
        ) from exc


# --------------------------------------------------
# Drift Report
# --------------------------------------------------

@app.get(
    "/monitoring/drift/report",
    response_class=HTMLResponse
)
def get_drift_report():
    if not DRIFT_REPORT_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Drift report is not available yet.",
        )

    try:
        html_content = DRIFT_REPORT_PATH.read_text(encoding="utf-8")
        return HTMLResponse(content=html_content)

    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to read drift report.",
        ) from exc


# --------------------------------------------------
# Standard Prediction
# --------------------------------------------------

@app.post("/predict")
def predict(order: OrderFeatures, request: Request):
    try:
        input_data = pd.DataFrame([order.model_dump()])

        prediction = int(model.predict(input_data)[0])
        probabilities = model.predict_proba(input_data)[0]

        delay_probability = float(probabilities[1])

        traffic_source = request.headers.get(
            "X-Traffic-Source",
            "unknown"
        ).lower()

        if traffic_source not in {"test", "production"}:
            traffic_source = "unknown"

        log_prediction(
            input_features=order.model_dump(),
            prediction=prediction,
            delay_probability=delay_probability,
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
            traffic_source=traffic_source,
        )

        return {
            "is_delayed": prediction,
            "prediction": (
                "Delayed" if prediction == 1 else "On Time"
            ),
            "delay_probability": round(delay_probability, 4),
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}",
        ) from exc
