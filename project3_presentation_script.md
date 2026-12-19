# Project #3 Presentation Script

Use this script in the order below. The brackets indicate what to show or demonstrate on the screen.

## 1. Opening

“Hello everyone. Today, for Project #3, I will present my self-taught study on XGBoost, which stands for Extreme Gradient Boosting.

The goal of this project is to understand how this advanced algorithm works, apply it to a real-world dataset, and deploy it in a production-style RESTful API.

I selected the California Housing dataset to predict median house values. My project must follow the required best practices for data cleaning and feature engineering and reach an R² score above 80%.

In class, we studied foundational models such as Linear Regression, Logistic Regression, KNN, K-Means, and single Decision Trees.

A single Decision Tree is easy to interpret, but it can be sensitive to noise and can easily overfit the training data. XGBoost solves this problem by combining many weak trees into one highly accurate ensemble model. It is especially effective for structured, tabular data.”

## 2. How XGBoost works — first part

[Stay on the XGBoost overview slide.]

“Unlike Random Forest, which builds trees independently and in parallel, XGBoost builds trees sequentially.

First, an initial simple tree makes a baseline prediction.

Second, the algorithm calculates the residual errors, meaning the difference between the actual values and the predicted values.

Third, the next tree is trained to correct those residual errors.

Finally, all tree predictions are combined through a weighted sum.

This process means that each new tree focuses on the mistakes made by the previous trees.”

## 3. How XGBoost works — second part

[Show the slide about the engineering features of XGBoost.]

“So, what makes XGBoost extreme?

First, it includes L1 and L2 regularization to penalize overly complex trees and reduce overfitting.

Second, it can handle missing values by learning the best direction for each split.

Third, it uses parallel optimization for faster training.

Fourth, it uses intelligent pruning. A branch is kept only if it makes a meaningful improvement to the objective function.

These features make XGBoost more efficient and often more accurate than a basic boosting implementation.”

## 4. Prediction tasks

[Show the supported prediction tasks slide.]

“XGBoost is designed for supervised tabular problems.

With `XGBRegressor`, we predict continuous numerical values. In this project, it predicts a California median house value.

With `XGBClassifier`, XGBoost can solve binary classification problems, such as fraud detection, and multi-class classification problems.”

## 5. Advantages

[Show the advantages slide.]

“XGBoost has several major advantages.

It usually provides strong predictive power on structured datasets. It can capture complex, nonlinear relationships and interactions between variables. It includes regularization and a learning rate to control overfitting.

It can also provide feature-importance scores, so we can understand which variables contribute most to the model.”

## 6. Limitations and trade-offs

[Show the limitations slide.]

“XGBoost also has limitations.

Because the final prediction combines hundreds of trees, it is less directly interpretable than Linear Regression or a single Decision Tree.

It also requires careful hyperparameter tuning. Tree depth, learning rate, number of estimators, subsample ratio, and regularization parameters can significantly affect the result.

Finally, XGBoost is mainly designed for structured tables. It is not usually the first choice for raw images, audio, or unstructured text.”

## 7. Transition from the slides to the notebook

[Leave the presentation slide and open `projet3_xgboost_housing.ipynb`.]

“Now that I have presented how XGBoost works and when it should be used, I will show how I applied it in the Jupyter notebook.

I followed five main stages: data overview, exploratory analysis, cleaning and feature engineering, model comparison, and saving the best model.”

---

# Jupyter Notebook Demonstration

## Step 1 — Import libraries and inspect the dataset

[Show the first notebook section.]

“In the first step, I import the necessary libraries:

- `pandas` and `numpy` for data manipulation and calculations;
- `matplotlib` and `seaborn` for visualization;
- `scikit-learn` for preprocessing and baseline models;
- `xgboost` for the new algorithm.

I then load `housing.csv`.

The dataset contains 20,640 rows and 10 columns. The target is `median_house_value`, which is a continuous numerical value measured in dollars.

I use `head()`, `info()`, `describe()`, and `isnull().sum()` to verify the columns, data types, statistical values, and missing values.

Only `total_bedrooms` has missing values: 207 rows are missing.”

## Step 2 — Explore the data

[Show the exploratory-analysis cell and its charts.]

“For exploratory analysis, I inspect the categories of `ocean_proximity`.

It contains five categories:

- `INLAND`
- `NEAR BAY`
- `NEAR OCEAN`
- `<1H OCEAN`
- `ISLAND`

I create a histogram for `median_house_value`. The chart shows a visible concentration around $500,001. This is a ceiling in the original data and can limit the model's ability to predict values above that amount.

I also create a correlation matrix.

The strongest positive correlation is approximately 0.69 between `median_income` and `median_house_value`. Therefore, neighborhoods with higher median income tend to have more expensive homes.

I also visualize the frequency of each `ocean_proximity` category.”

## Step 3 — Clean the data and create features

[Show the cleaning and feature-engineering cell.]

“This step follows data-preparation best practices.

First, I calculate the median of `total_bedrooms`.

```python
median_bedrooms = data["total_bedrooms"].median()
data["total_bedrooms"] = data["total_bedrooms"].fillna(
    median_bedrooms
)
```

I replace the 207 missing bedroom values with this median.

Second, I create three ratios that provide useful domain information:

- `rooms_per_household`
- `bedrooms_per_room`
- `population_per_household`

For example, these calculations show the relationship between the total count and the number of households or rooms.

Third, I encode `ocean_proximity` using dummy variables with `pd.get_dummies()`.

```python
data_encoded = pd.get_dummies(
    data,
    columns=["ocean_proximity"],
    drop_first=True
)
```

This converts a text category into numeric binary columns.”

## Step 4 — Split the data before scaling

[Still show the cleaning/preprocessing cell.]

“I separate the dataset into 80% training data and 20% test data.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

The split happens before scaling.

For the models that require scaled data, I fit `StandardScaler` only on `X_train`. I use `transform()` for `X_test`, so the test set does not influence the scaler.

In this notebook, the Linear Regression and KNN models use scaled data. XGBoost and the Decision Tree use the original numerical and encoded feature columns.”

## Step 5 — Train and compare the models

[Show the model-training cell and comparison table.]

“I train four models:

- Linear Regression;
- KNN with seven neighbors;
- Decision Tree;
- XGBoost.

I compare the models using:

- $R^2$, which explains how much target variability the model captures;
- RMSE, the root mean squared prediction error;
- MAE, the average absolute prediction error.

The results are:

| Model | R² | RMSE | MAE |
|---|---:|---:|---:|
| Linear Regression | 59.70% | $72,668.54 | $50,888.66 |
| KNN | 71.01% | $61,631.14 | $41,353.86 |
| Decision Tree | 67.73% | $65,032.71 | $40,513.72 |
| XGBoost | 84.50% | $45,073.51 | $29,530.89 |

XGBoost is the best model. It reaches an R² of 84.50%, so it exceeds the required 80% threshold.

It also has the lowest RMSE and MAE. This means that, among the tested models, XGBoost makes the smallest average and squared prediction errors.”

## Step 6 — Save the model

[Show the model-saving cell.]

“After selecting XGBoost, I save an artifact containing everything needed for deployment:

- the trained model;
- the exact list of feature columns;
- the median used for missing bedroom values;
- the available ocean-proximity categories;
- the scaler information.

```python
artifact = {
    "model_name": best_name,
    "model": best_model,
    "scaler": scaler if best_use_scaled else None,
    "use_scaled": best_use_scaled,
    "feature_columns": list(X.columns),
    "median_bedrooms": float(median_bedrooms),
    "ocean_categories": sorted(
        df["ocean_proximity"].unique().tolist()
    )
}

joblib.dump(
    artifact,
    "housing_model_artifact.joblib"
)
```

The file `housing_model_artifact.joblib` contains the XGBoost model and the preprocessing information. Saving this information is necessary because the API must reproduce the notebook's transformations exactly.”

## Step 7 — Notebook transition to the API

[Leave the notebook and open the project folders.]

“The notebook demonstrates training and comparison. The next step is deployment.

I copied or generated the `housing_model_artifact.joblib` file inside the `housing_api` folder and built a Flask RESTful API that uses the saved model.”

---

# RESTful API Demonstration

## API structure

[Show the `housing_api` folder or open the important files.]

“The API folder contains:

- `app.py`, the Flask application;
- `templates/index.html`, the HTML page;
- `static/style.css`, the CSS design;
- `housing_model_artifact.joblib`, the saved model;
- `verify_real_sample.py`, the real-data verification script;
- `requirements.txt`;
- `README.md`.

The application defines:

- `/` to display the web form;
- `/health` to verify that the application and model are available;
- `/api/predict` to receive JSON and generate a prediction.”

## Explain the API input transformation

[Open `app.py` and point to `build_features()`.]

“The `build_features()` function reads the JSON values submitted by the browser.

It checks that all required numerical fields are numbers and finite values.

If `total_bedrooms` is missing or `null`, the API replaces it with the median calculated in the notebook.

It verifies that `households` and `total_rooms` are greater than zero.

It validates `ocean_proximity` against the categories saved in the model artifact.

It then recreates the three ratios:

- `rooms_per_household`;
- `bedrooms_per_room`;
- `population_per_household`.

It creates the dummy-variable columns for the selected category and orders all columns exactly as in the training notebook.

Then it sends the final feature table to XGBoost.”

## Start the API

[Open a terminal in `housing_api`.]

“To start the API, I install the requirements and run `app.py`.

```bash
python -m pip install -r requirements.txt
python app.py
```

The application runs on `http://127.0.0.1:5000`.”

[Open the browser and show `http://127.0.0.1:5000`.]

“This is the CSS-styled interface. The form is written in HTML and sends a JSON `POST` request to `/api/predict`.”

## Example live prediction

[Enter the following values in the interface:]

| Field | Value |
|---|---:|
| Median income | 3.87 |
| Median age | 29 |
| Total rooms | 1665 |
| Total bedrooms | Leave blank or enter 348 |
| Population | 733 |
| Households | 348 |
| Longitude | -121.89 |
| Latitude | 37.77 |
| Ocean proximity | INLAND |

“This example represents a California neighborhood.

The median income value is 3.87. In this dataset, that value represents tens of thousands of dollars, so it corresponds to approximately $38,700.

The browser sends these values to the API as JSON.

If I leave `total_bedrooms` blank, the API automatically uses the median bedroom count learned during training.

After clicking Estimate home value, the page displays the predicted median housing value.”

## Explain the JSON request

[If useful, show a JSON request in the browser developer tools or in a terminal.]

“The request body is:

```json
{
  "longitude": -121.89,
  "latitude": 37.77,
  "housing_median_age": 29,
  "total_rooms": 1665,
  "total_bedrooms": null,
  "population": 733,
  "households": 348,
  "median_income": 3.87,
  "ocean_proximity": "INLAND"
}
```

A possible API response is:

```json
{
  "model": "XGBoost",
  "predicted_median_house_value": 193435.921875,
  "currency": "USD"
}
```

The page formats this result using the user's locale and displays it as a median home value.”

## Verify with real dataset data

[Open `verify_real_sample.py` or run it in the terminal.]

“It is not enough to test only with values entered manually. The project must use real data to verify that the deployed model is correct.

The verification script loads `housing.csv`, recreates the same test split with `random_state=42`, and selects a real held-out row.

It then:

1. replaces missing bedrooms with the saved median;
2. sends the real row to `/api/predict`;
3. calculates the prediction directly with the loaded model artifact;
4. compares the API prediction with the direct prediction;
5. prints the observed real house value.

The command is:

```bash
python verify_real_sample.py ../housing.csv
```

This check confirms that the API reproduces the model's result and proves that the input transformations do not change the prediction.

The real verification row is compared with the direct XGBoost prediction, and the API must match that prediction.”

---

# Final Closing

[Return to the Slide 9 closing slide.]

“In this project, I first introduced XGBoost and explained how sequential boosting works.

I then cleaned the California Housing dataset, analyzed it, created derived features, encoded categorical variables, and split the data for testing.

I compared four models. XGBoost achieved the highest R² score, 84.50%, exceeding the required 80% target. It also had the lowest RMSE and MAE.

I saved the best model and its preprocessing information, deployed it with Flask as a RESTful API, and designed a CSS-styled interface.

Finally, I demonstrated the interface and verified the API with a real row from the dataset.

Thank you for your attention.”

**Questions**
