from __future__ import annotations

import csv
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

    required = ["Recency", "Frequency", "Monetary"]
    try:
        with data_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream, strict=True)
            header = next((row for row in rows if row and not (len(row) == 1 and not row[0].strip())), [])
            # Pandas' C parser can silently truncate a field at a NUL byte.
            # Reject it before the CSV reaches either the dashboard or the CLI.
            if any("\x00" in field for field in header):
                raise LoaderError("Customer CSV header contains a NUL character")
            if any(header.count(column) > 1 for column in required):
                raise LoaderError("Customer CSV contains duplicate RFM columns")
            if len(set(header)) != len(header):
                raise LoaderError("Customer CSV header contains duplicate column names")
            if not set(required).issubset(header):
                raise LoaderError("Customer CSV header must contain Recency, Frequency, Monetary columns")
            for row in rows:
                if not row or (len(row) == 1 and not row[0].strip()):
                    continue
                if any("\x00" in field for field in row):
                    raise LoaderError(f"Customer CSV row ending at line {rows.line_num} contains a NUL character")
                if len(row) != len(header):
                    raise LoaderError(f"Customer CSV row ending at line {rows.line_num} does not match the header width")
            stream.seek(0)
            data = pd.read_csv(stream)
    except (OSError, UnicodeError, ValueError, pd.errors.ParserError, csv.Error) as exc:
        raise LoaderError("Unable to read customer CSV") from exc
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

