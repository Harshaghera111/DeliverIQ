"""Optional GPU inference module using NVIDIA nvForest.

Reuses the existing fitted preprocessing and Random Forest steps from
models/best_model.joblib without modifying CPU inference or saved models.
"""
from collections.abc import Mapping, Sequence
from pathlib import Path
import threading
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from data_preprocessing import BASE, FEATURES

MODEL_PATH: Path = BASE / "models" / "best_model.joblib"
DEFAULT_CHUNK_SIZE = 100_000

_init_lock = threading.Lock()
_prep: Any = None
_gpu_model: Any = None


def load_gpu_model() -> tuple[Any, Any]:
    """Lazily load best_model.joblib and initialize the nvForest GPU model once.

    Thread-safe. Raises RuntimeError if GPU dependencies, a CUDA device, or
    model loading fail. Never falls back to CPU.
    """
    global _prep, _gpu_model
    if _prep is not None and _gpu_model is not None:
        return _prep, _gpu_model

    with _init_lock:
        if _prep is not None and _gpu_model is not None:
            return _prep, _gpu_model

        try:
            import cupy as cp
            import nvforest
        except ImportError as exc:
            raise RuntimeError(
                "GPU inference requires 'nvforest' and 'cupy' installed in this environment "
                "(activate .venv-gpu)."
            ) from exc

        try:
            device_count = cp.cuda.runtime.getDeviceCount()
        except Exception as exc:
            raise RuntimeError(f"CUDA runtime initialization failed: {exc}") from exc

        if device_count < 1:
            raise RuntimeError("No CUDA-capable GPU detected; GPU inference cannot run.")

        if not MODEL_PATH.exists():
            raise RuntimeError(f"Saved model not found at {MODEL_PATH}")

        try:
            pipeline = joblib.load(MODEL_PATH)
            prep = pipeline.named_steps["prep"]
            rf = pipeline.named_steps["model"]
        except Exception as exc:
            raise RuntimeError(f"Failed to load pipeline steps from {MODEL_PATH}: {exc}") from exc

        try:
            gpu_model = nvforest.load_from_sklearn(rf, device="gpu")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize nvForest GPU model from {type(rf).__name__}: {exc}"
            ) from exc

        _prep = prep
        _gpu_model = gpu_model
        return _prep, _gpu_model


def _to_feature_frame(rows: pd.DataFrame | Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    if isinstance(rows, pd.DataFrame):
        df = rows
    elif isinstance(rows, (str, bytes, bytearray, Mapping)) or not isinstance(rows, Sequence):
        raise TypeError(
            "rows must be a pandas DataFrame or a sequence of mapping/dict rows, "
            f"got {type(rows).__name__}. For a single dict, use predict_delivery_time_gpu()."
        )
    else:
        row_list = list(rows)
        if not row_list:
            return pd.DataFrame(columns=FEATURES)
        for idx, item in enumerate(row_list):
            if not isinstance(item, Mapping):
                raise TypeError(
                    f"Each batch item must be a mapping/dict, got {type(item).__name__} at index {idx}."
                )
        df = pd.DataFrame(row_list)

    if len(df) == 0:
        return df.reindex(columns=FEATURES)

    missing = [col for col in FEATURES if col not in df.columns]
    if missing:
        extra = [col for col in df.columns if col not in FEATURES]
        detail = f" Unexpected columns: {extra}." if extra else ""
        raise ValueError(f"Missing required feature columns: {missing}.{detail}")

    return df.reindex(columns=FEATURES)


def _preprocess_to_float32(prep: Any, df: pd.DataFrame) -> np.ndarray:
    transformed = prep.transform(df)
    if sp.issparse(transformed):
        transformed = transformed.toarray()
    return np.ascontiguousarray(transformed, dtype=np.float32)


def _predict_chunk(prep: Any, gpu_model: Any, chunk_df: pd.DataFrame) -> np.ndarray:
    features_f32 = _preprocess_to_float32(prep, chunk_df)
    try:
        gpu_out = gpu_model.predict(features_f32)
        return np.asarray(gpu_out.get().ravel(), dtype=np.float64)
    except Exception as exc:
        raise RuntimeError(
            f"GPU inference failed for batch shape={features_f32.shape}, "
            f"dtype={features_f32.dtype}: {exc}"
        ) from exc


def predict_batch_gpu(
    rows: pd.DataFrame | Sequence[Mapping[str, Any]],
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
) -> np.ndarray:
    """Predict delivery times (minutes) on GPU for a batch of rows.

    Args:
        rows: DataFrame or sequence of dicts containing keys from FEATURES.
        chunk_size: Maximum rows per GPU inference call (None disables chunking).

    Returns:
        1D NumPy float64 array of predicted delivery times in minutes.
    """
    if chunk_size is not None and (isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1):
        raise ValueError(f"chunk_size must be a positive integer or None, got {chunk_size!r}.")

    df = _to_feature_frame(rows)
    n_rows = len(df)
    if n_rows == 0:
        return np.empty((0,), dtype=np.float64)

    prep, gpu_model = load_gpu_model()
    if chunk_size is None or n_rows <= chunk_size:
        return _predict_chunk(prep, gpu_model, df)

    preds = np.empty(n_rows, dtype=np.float64)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        preds[start:end] = _predict_chunk(prep, gpu_model, df.iloc[start:end])
    return preds


def predict_delivery_time_gpu(inputs: dict[str, Any]) -> float:
    """Predict delivery time (minutes) on GPU for a single order dict."""
    return float(predict_batch_gpu([inputs])[0])


if __name__ == "__main__":
    sample = {
        "Delivery_person_Age": 28,
        "Delivery_person_Ratings": 4.6,
        "distance_km": 8.0,
        "Vehicle_condition": 1,
        "multiple_deliveries": 1,
        "prep_time_min": 10,
        "pickup_hour": 19,
        "day_of_week": 4,
        "is_weekend": 0,
        "Weather_conditions": "Sunny",
        "Road_traffic_density": "High",
        "Type_of_order": "Meal",
        "Type_of_vehicle": "motorcycle",
        "Festival": "No",
        "City": "Urban",
    }
    print(f"Predicted delivery time (GPU): {predict_delivery_time_gpu(sample):.4f} minutes")
