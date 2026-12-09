from __future__ import annotations

from pathlib import Path

import numpy as np
import joblib
import pandas as pd


class LoaderError(Exception):
    pass


def load_models(
    model_path: str | Path = "models/kmeans_model.pkl",
    scaler_path: str | Path = "models/rfm_scaler.pkl",
):
    model_path = Path(model_path)
    scaler_path = Path(scaler_path)

    if not model_path.is_file():
        raise LoaderError(f"Model file not found: {model_path}")
    if not scaler_path.is_file():
        raise LoaderError(f"Scaler file not found: {scaler_path}")

    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
    except Exception as exc:
        raise LoaderError("Unable to load model artifacts; check file integrity and library versions") from exc
    if not callable(getattr(model, "predict", None)):
        raise LoaderError("Model artifact must provide a predict method")
    if not callable(getattr(scaler, "transform", None)):
        raise LoaderError("Scaler artifact must provide a transform method")
    return model, scaler


def load_data(data_path: str | Path = "data/clustered_rfm_data.csv") -> pd.DataFrame:
    data_path = Path(data_path)
    if not data_path.is_file():
        raise LoaderError(f"Data file not found or is not a regular file: {data_path}")

    try:
        data = pd.read_csv(data_path)
    except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as exc:
        raise LoaderError("Unable to read customer CSV") from exc
    required = ["Recency", "Frequency", "Monetary"]
    if data.empty or not set(required).issubset(data.columns):
        raise LoaderError("Customer CSV must contain rows and Recency, Frequency, Monetary columns")
    try:
        if any(pd.api.types.is_bool_dtype(data[column]) for column in required):
            raise ValueError("boolean RFM values")
        values = data[required].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(values.to_numpy(dtype=float)).all() or (values < 0).any().any():
            raise ValueError("invalid RFM values")
    except (TypeError, ValueError) as exc:
        raise LoaderError("RFM columns must contain finite nonnegative numbers") from exc
    data[required] = values
    return data
