"""Vercel serverless endpoint for customer segmentation and optional AI strategy."""
from __future__ import annotations

import http.client
import json
import math
import re
import sys
from functools import lru_cache
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from customer_seg.loaders import LoaderError, load_models
from customer_seg.ai import AIServiceError
from customer_seg.config import gemini_model_from_environment, google_api_key_from_environment
from customer_seg.predict import (
    CLUSTER_LABELS, CLUSTER_PROFILES, predict_customer_cluster, validate_numeric_input,
)


@lru_cache(maxsize=1)
def models():
    return load_models(ROOT / "models/kmeans_model.pkl", ROOT / "models/rfm_scaler.pkl")


def generate_marketing_strategy(cluster: int, recency: float, frequency: float, monetary: float) -> str | None:
    key = google_api_key_from_environment()
    if not key:
        return None
    from customer_seg.ai import build_marketing_prompt
    prompt = build_marketing_prompt(cluster, recency, frequency, monetary)
    model = gemini_model_from_environment()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", model):
        raise AIServiceError("Invalid Gemini model identifier")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    request = Request(url, data=payload, headers={
        "Content-Type": "application/json", "x-goog-api-key": key
    }, method="POST")
    try:
        with urlopen(request, timeout=20) as response:
            result = json.load(response)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise AIServiceError("Gemini returned invalid JSON") from exc
    return extract_strategy_text(result)


def extract_strategy_text(result: object) -> str:
    candidates = result.get("candidates") if isinstance(result, dict) else None
    if not isinstance(candidates, list):
        raise AIServiceError("Gemini returned no strategy text")
    for candidate in candidates:
        content = candidate.get("content") if isinstance(candidate, dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            continue
        text_parts = []
        for part in parts:
            if not isinstance(part, dict) or part.get("thought") is True:
                continue
            value = part.get("text")
            if isinstance(value, str) and value.strip():
                text_parts.append(value.strip())
        if text_parts:
            return "\n".join(text_parts)
    raise AIServiceError("Gemini returned no strategy text")


def predict(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object")
    generate_strategy = payload.get("generate_strategy", False)
    if not isinstance(generate_strategy, bool):
        raise ValueError("generate_strategy must be a boolean")
    values = []
    for name in ("recency", "frequency", "monetary"):
        value = payload.get(name)
        # Do not convert strings or bools to numeric values.
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            raise ValueError(f"{name} must be a number")
        values.append(validate_numeric_input(value, name))
    model, scaler = models()
    try:
        cluster = predict_customer_cluster(model, scaler, *values, transform="log1p")
    except (ValueError, TypeError, OverflowError) as exc:
        # All client values have passed validation. The remaining failure is in inference.
        raise LoaderError("Model artifacts could not produce a prediction") from exc
    result = {
        "cluster": cluster,
        "label": CLUSTER_LABELS[cluster],
        "profile": CLUSTER_PROFILES[cluster],
    }
    if generate_strategy:
        try:
            result["strategy"] = generate_marketing_strategy(cluster, *values)
        except (AIServiceError, URLError, TimeoutError, ConnectionError, http.client.HTTPException):
            result["strategy"] = None
            result["strategy_status"] = "unavailable"
        else:
            result["strategy_status"] = (
                "not_configured" if result["strategy"] is None else "generated"
            )
    return result


def _invalid_json_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def _finite_json_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number is outside the finite floating-point range")
    return number


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON request contains a duplicate object key")
        result[key] = value
    return result


class handler(BaseHTTPRequestHandler):
    def respond(self, code: int, value: dict):
        output = json.dumps(value, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(output)))
        self.end_headers()
        self.wfile.write(output)

    def do_GET(self):
        if urlsplit(self.path).path != "/api/predict":
            return self.respond(404, {"error": "Endpoint not found"})
        self.respond(200, {"status": "ok", "service": "customer-segmentation"})

    def do_POST(self):
        if urlsplit(self.path).path != "/api/predict":
            return self.respond(404, {"error": "Endpoint not found"})
        media_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if media_type != "application/json":
            return self.respond(415, {"error": "Content-Type must be application/json"})
        try:
            length = self.headers.get("Content-Length")
            if length is None:
                return self.respond(411, {"error": "Content-Length is required"})
            if not re.fullmatch(r"[0-9]+", length):
                return self.respond(400, {"error": "Invalid Content-Length"})
            size = int(length)
            if size == 0:
                return self.respond(400, {"error": "JSON request body is empty"})
            if size > 8192:
                return self.respond(413, {"error": "Request must contain at most 8 KB of JSON"})
            body = self.rfile.read(size)
            if len(body) != size:
                return self.respond(400, {"error": "Incomplete JSON request body"})
            try:
                payload = json.loads(
                    body, object_pairs_hook=_unique_json_object,
                    parse_constant=_invalid_json_constant, parse_float=_finite_json_float,
                )
            except RecursionError:
                return self.respond(400, {"error": "JSON request body is nested too deeply"})
            result = predict(payload)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return self.respond(400, {"error": str(exc)})
        except LoaderError:
            return self.respond(503, {"error": "Model artifacts are unavailable"})
        except (HTTPError, URLError, TimeoutError):
            return self.respond(502, {"error": "AI strategy service is temporarily unavailable"})
        except Exception:
            return self.respond(500, {"error": "Prediction service encountered an unexpected error"})
        self.respond(200, result)
