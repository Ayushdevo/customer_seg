from __future__ import annotations

import math
from numbers import Integral, Real
from collections.abc import Mapping, Set

import numpy as np
import pandas as pd

CLUSTER_LABELS = {
    0: "The VIPs",
    1: "Churn Risk",
    2: "The Bargain Hunters",
}

CLUSTER_PROFILES = {
    0: "High-value customers with strong purchase frequency and loyalty.",
    1: "Customers showing signs of churn due to reduced recent activity.",
    2: "Price-sensitive buyers who respond to value-driven offers.",
}


def validate_numeric_input(value: float, name: str, minimum: float = 0.0) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not finite:
        raise ValueError(f"{name} must be a finite number")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


RFM_COLUMNS = ("Recency", "Frequency", "Monetary")


def predict_customer_cluster(model, scaler, recency: float, frequency: float, monetary: float, *,
                             transform: str = "none") -> int:
    return predict_customer_clusters(model, scaler, [(recency, frequency, monetary)],
                                     transform=transform)[0]


def predict_customer_clusters(model, scaler, rows, *, transform: str = "none") -> list[int]:
    """Validate all RFM rows, then call each fitted estimator once in row order."""
    if transform not in ("none", "log1p"):
        raise ValueError("Unsupported feature transform")
    validated = []
    for row_number, row in enumerate(rows, start=1):
        try:
            if isinstance(row, (str, bytes, Mapping, Set)) or np.ma.is_masked(row) or len(row) != len(RFM_COLUMNS):
                raise ValueError("expected three RFM features")
            validated.append([validate_numeric_input(value, name)
                              for name, value in zip(RFM_COLUMNS, row)])
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Row {row_number}: {exc}") from exc
    if not validated:
        return []
    features = np.asarray(validated, dtype=float)
    if transform == "log1p":
        features = np.log1p(features)
    names = list(RFM_COLUMNS)
    if hasattr(scaler, "feature_names_in_"):
        raw_names = scaler.feature_names_in_
        if isinstance(raw_names, (str, bytes, Mapping, Set)) or np.ma.is_masked(raw_names):
            raise ValueError("Scaler feature names must be Recency, Frequency, and Monetary")
        try:
            names = list(raw_names)
        except TypeError as exc:
            raise ValueError("Scaler feature names must be Recency, Frequency, and Monetary") from exc
        if (len(names) != 3 or not all(isinstance(name, str) for name in names)
                or set(names) != set(RFM_COLUMNS)):
            raise ValueError("Scaler feature names must be Recency, Frequency, and Monetary")
        input_data = pd.DataFrame(features, columns=list(RFM_COLUMNS))[names]
    else:
        input_data = features
    try:
        raw_scaled = scaler.transform(input_data)
        if np.ma.is_masked(raw_scaled):
            raise ValueError("Scaler output contains masked features")
        if isinstance(raw_scaled, (list, tuple)) and any(
                isinstance(value, (bool, np.bool_))
                for value in np.asarray(raw_scaled, dtype=object).flat):
            raise ValueError("Scaler output contains boolean features")
        scaled_data = np.asarray(raw_scaled)
    except Exception as exc:
        raise ValueError("Scaler could not transform the validated RFM features") from exc
    numeric = scaled_data.dtype.kind in "iuf"
    if scaled_data.shape != (len(validated), 3) or not numeric or not np.isfinite(scaled_data).all():
        if len(validated) == 1:
            raise ValueError("Scaler must return one row of three finite numeric features")
        raise ValueError("Scaler must return three finite numeric features per input row")
    model_names = getattr(model, "feature_names_in_", None)
    if model_names is not None:
        if isinstance(model_names, (str, bytes, Mapping, Set)) or np.ma.is_masked(model_names):
            raise ValueError("Model feature names must be Recency, Frequency, and Monetary")
        try:
            model_names = list(model_names)
        except TypeError as exc:
            raise ValueError("Model feature names must be Recency, Frequency, and Monetary") from exc
        if (len(model_names) != 3 or not all(isinstance(name, str) for name in model_names)
                or set(model_names) != set(RFM_COLUMNS)):
            raise ValueError("Model feature names must be Recency, Frequency, and Monetary")
        scaled_data = pd.DataFrame(scaled_data, columns=names)[model_names]
    # Preserve individual label types: NumPy can coerce [True, 0] into
    # integers and accidentally bypass the boolean-label check.
    try:
        raw_predictions = model.predict(scaled_data)
        if np.ma.is_masked(raw_predictions):
            raise ValueError("Model output contains masked cluster labels")
        predictions = np.asarray(raw_predictions, dtype=object)
    except Exception as exc:
        raise ValueError("Model could not predict clusters from validated features") from exc
    if predictions.shape != (len(validated),):
        raise ValueError("Model must return exactly one cluster label per input row")
    return [_validated_label(label) for label in predictions]


def _validated_label(label) -> int:
    if isinstance(label, (bool, np.bool_)) or not isinstance(label, Real):
        raise ValueError("Model cluster label must be a finite integer")
    if not isinstance(label, Integral) and (not math.isfinite(label) or label != int(label)):
        raise ValueError("Model cluster label must be a finite integer")
    cluster = int(label)
    if cluster not in CLUSTER_LABELS:
        raise ValueError(f"Unknown cluster id returned by model: {cluster}")
    return cluster

