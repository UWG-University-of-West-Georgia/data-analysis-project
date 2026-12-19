from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "housing_model_artifact.joblib"
artifact = joblib.load(MODEL_PATH)

NUMERIC_FIELDS = (
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
)
REQUIRED_NUMERIC_FIELDS = tuple(
    field for field in NUMERIC_FIELDS if field != "total_bedrooms"
)

app = Flask(__name__)


class InputError(ValueError):
    pass


def build_features(payload: dict[str, Any]) -> pd.DataFrame:
    numeric_values: dict[str, float] = {}
    for field in REQUIRED_NUMERIC_FIELDS:
        value = payload.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InputError(f"'{field}' must be a number.")
        if not math.isfinite(value):
            raise InputError(f"'{field}' must be finite.")
        numeric_values[field] = float(value)

    bedrooms = payload.get("total_bedrooms")
    if bedrooms is None:
        numeric_values["total_bedrooms"] = float(artifact["median_bedrooms"])
    elif isinstance(bedrooms, bool) or not isinstance(bedrooms, (int, float)):
        raise InputError("'total_bedrooms' must be a number or null.")
    elif not math.isfinite(bedrooms):
        raise InputError("'total_bedrooms' must be finite.")
    else:
        numeric_values["total_bedrooms"] = float(bedrooms)

    if numeric_values["households"] <= 0 or numeric_values["total_rooms"] <= 0:
        raise InputError("'households' and 'total_rooms' must be greater than zero.")

    ocean_proximity = payload.get("ocean_proximity")
    if ocean_proximity not in artifact["ocean_categories"]:
        choices = ", ".join(artifact["ocean_categories"])
        raise InputError(f"'ocean_proximity' must be one of: {choices}.")

    numeric_values["rooms_per_household"] = (
        numeric_values["total_rooms"] / numeric_values["households"]
    )
    numeric_values["bedrooms_per_room"] = (
        numeric_values["total_bedrooms"] / numeric_values["total_rooms"]
    )
    numeric_values["population_per_household"] = (
        numeric_values["population"] / numeric_values["households"]
    )

    for category in artifact["ocean_categories"]:
        feature_name = f"ocean_proximity_{category}"
        if feature_name in artifact["feature_columns"]:
            numeric_values[feature_name] = float(ocean_proximity == category)

    features = pd.DataFrame(
        [{name: numeric_values.get(name, 0.0) for name in artifact["feature_columns"]}],
        columns=artifact["feature_columns"],
    )
    if artifact["use_scaled"]:
        features = artifact["scaler"].transform(features)
    return features


@app.get("/")
def home():
    return render_template(
        "index.html",
        model_name=artifact["model_name"],
        ocean_categories=artifact["ocean_categories"],
    )


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": artifact["model_name"]})


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    try:
        features = build_features(payload)
    except InputError as error:
        return jsonify({"error": str(error)}), 400

    predicted_value = float(artifact["model"].predict(features)[0])
    return jsonify(
        {
            "model": artifact["model_name"],
            "predicted_median_house_value": predicted_value,
            "currency": "USD",
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
