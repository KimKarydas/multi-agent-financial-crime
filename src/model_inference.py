import joblib
import numpy as np
from pathlib import Path

from src.ml_pipeline.data_cleaning import clean_data
from src.ml_pipeline.feature_engineering import feature_engineering

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "aml_lightgbm_model.joblib"


def load_model():
    return joblib.load(MODEL_PATH)


def predict_money_laundering(data, artifact=None):

    if artifact is None:
        artifact = load_model()

    data = clean_data(data)

    data = feature_engineering(data)

    X = data[artifact["feature_columns"]]

    X_processed = artifact["preprocessor"].transform(
        X
    ).astype(np.float32)

    data["laundering_score"] = (
        artifact["model"].predict_proba(X_processed)[:, 1]
    )

    data["predicted_laundering"] = (
        data["laundering_score"] >= artifact["threshold"]
    )

    return data


def get_model_information(artifact=None):

    if artifact is None:
        artifact = load_model()

    return {
        key: value
        for key, value in artifact.items()
        if key not in ["model", "preprocessor"]
    }