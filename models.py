import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor
)

from xgboost import XGBRegressor


FEATURE_COLUMNS = ["year", "gdp", "population"]
TARGET_COLUMN = "co2"


def get_models():
    return {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            random_state=42
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=100,
            random_state=42
        ),

        "XGBoost": XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
    }


def train_models(df):

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    models = get_models()

    model_results = []

    trained_models = {}

    best_model = None
    best_r2 = -999

    for model_name, model in models.items():

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        r2 = r2_score(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))

        model_results.append({
            "Model": model_name,
            "R2": r2,
            "MAE": mae,
            "RMSE": rmse
        })

        trained_models[model_name] = pipeline

        if r2 > best_r2:
            best_r2 = r2
            best_model = pipeline
            best_model_name = model_name

    results_df = pd.DataFrame(model_results)

    return {
        "best_model": best_model,
        "best_model_name": best_model_name,
        "results_df": results_df,
        "trained_models": trained_models
    }


def generate_predictions(df, model):

    X = df[FEATURE_COLUMNS]

    df = df.copy()

    df["predicted_co2"] = model.predict(X)

    return df


def custom_prediction(model, year, gdp, population):

    input_df = pd.DataFrame({
        "year": [year],
        "gdp": [gdp],
        "population": [population]
    })

    prediction = model.predict(input_df)[0]

    return float(prediction)