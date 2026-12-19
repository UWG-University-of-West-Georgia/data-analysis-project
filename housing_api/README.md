# California Housing Price API

This Flask application loads the saved model and applies the same median
imputation, feature engineering, categorical encoding, feature ordering, and
optional scaling used by the training notebook.

## Run locally

From this directory, install the packages and start the application:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` for the styled form. The API is available at
`POST http://127.0.0.1:5000/api/predict`; `GET /health` checks that the model
loaded successfully.

Example request:

```json
{
  "longitude": -121.89,
  "latitude": 37.77,
  "housing_median_age": 29,
  "total_rooms": 1665,
  "total_bedrooms": 348,
  "population": 733,
  "households": 348,
  "median_income": 3.87,
  "ocean_proximity": "INLAND"
}
```

`total_bedrooms` may be `null`; in that case, the training-set median saved in
the model artifact is used.

## Verify against a real held-out row

With the project's `housing.csv` next to the `housing_api` directory, run:

```bash
python verify_real_sample.py ../housing.csv
```

The script sends one row from the notebook's held-out split through the API and
compares it with the direct model prediction and the observed house value.
