from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app import app


def direct_prediction(row: pd.Series, artifact: dict) -> float:
    bedrooms = row["total_bedrooms"]
    if pd.isna(bedrooms):
        bedrooms = artifact["median_bedrooms"]

    features = {
        "longitude": row["longitude"],
        "latitude": row["latitude"],
        "housing_median_age": row["housing_median_age"],
        "total_rooms": row["total_rooms"],
        "total_bedrooms": bedrooms,
        "population": row["population"],
        "households": row["households"],
        "median_income": row["median_income"],
    }
    features["rooms_per_household"] = features["total_rooms"] / features["households"]
    features["bedrooms_per_room"] = features["total_bedrooms"] / features["total_rooms"]
    features["population_per_household"] = features["population"] / features["households"]

    for category in artifact["ocean_categories"]:
        name = f"ocean_proximity_{category}"
        if name in artifact["feature_columns"]:
            features[name] = float(row["ocean_proximity"] == category)

    matrix = pd.DataFrame(
        [{name: features.get(name, 0.0) for name in artifact["feature_columns"]}],
        columns=artifact["feature_columns"],
    )
    if artifact["use_scaled"]:
        matrix = artifact["scaler"].transform(matrix)
    return float(artifact["model"].predict(matrix)[0])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check the API using an actual row from the held-out housing data."
    )
    parser.add_argument("csv_path", type=Path, help="Path to housing.csv")
    args = parser.parse_args()

    data = pd.read_csv(args.csv_path)
    _, test_indices = train_test_split(
        data.index, test_size=0.2, random_state=42
    )
    row = data.loc[test_indices[0]]

    model_path = Path(__file__).resolve().parent / "housing_model_artifact.joblib"
    artifact = joblib.load(model_path)
    payload = {
        key: None if pd.isna(value) else value
        for key, value in row.drop(labels=["median_house_value"]).to_dict().items()
    }

    with app.test_client() as client:
        response = client.post("/api/predict", json=payload)
    if response.status_code != 200:
        raise RuntimeError(
            f"API returned {response.status_code}: {response.get_json()}"
        )

    api_value = response.get_json()["predicted_median_house_value"]
    expected_value = direct_prediction(row, artifact)
    if not np.isclose(api_value, expected_value, rtol=1e-6, atol=1e-3):
        raise AssertionError(
            f"API prediction {api_value} differs from direct model prediction "
            f"{expected_value}."
        )

    actual_value = float(row["median_house_value"])
    print(f"Test row index: {row.name}")
    print(f"Observed value: ${actual_value:,.2f}")
    print(f"API prediction: ${api_value:,.2f}")
    print(f"Absolute error: ${abs(api_value - actual_value):,.2f}")
    print("API result matches direct model prediction.")


if __name__ == "__main__":
    main()
