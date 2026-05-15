"""
============================================================================
pipeline.py
============================================================================
Core data-science "engine" for the:

    AI-Driven Automated CO2 Emission Analytics and Visualization System
    for Climate Decision Support

This module contains every BACK-END step of the project so that the
Streamlit dashboard (app.py) stays clean and only deals with the UI.

Pipeline steps implemented here
-------------------------------
    1. validate_columns()        -> check the uploaded dataset is usable
    2. preprocess_data()         -> clean / filter / prepare the data
    3. run_eda()                 -> Exploratory Data Analysis + statistics
    4. train_model()             -> Linear Regression predictive model
    5. predict_future()          -> forecast CO2 for future years (2030, 2040)
    6. build_processed_dataframe()-> combine history + predictions
    7. generate_insights()       -> AI-style climate insight paragraphs
    8. generate_decision_support()-> final decision-support summary

Libraries used: pandas, numpy, scikit-learn
============================================================================
"""

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor
)

from xgboost import XGBRegressor

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
# These are the columns the system *needs* in order to run.
REQUIRED_COLUMNS = ["country", "year", "co2", "gdp", "population"]

# The machine-learning model learns: co2 = f(year, gdp, population)
FEATURE_COLUMNS = ["year", "gdp", "population"]
TARGET_COLUMN = "co2"

# Data before 1990 is dropped (older records are sparse / less reliable).
MIN_YEAR = 1990


# ===========================================================================
# STEP 0 - DATASET VALIDATION
# ===========================================================================
def validate_columns(df: pd.DataFrame):
    """
    Check whether the uploaded dataset contains the required columns.

    What it does
    ------------
    * Standardises column names (lower-case + stripped of spaces) so that
      'Country', ' country ' and 'country' are all treated the same.
    * Compares the cleaned column names against REQUIRED_COLUMNS.

    Returns
    -------
    is_valid : bool          -> True if every required column is present
    missing  : list[str]     -> the columns that are missing (empty if valid)
    df       : pd.DataFrame  -> the dataframe with standardised column names
    """
    # Make a copy so we never modify the caller's original dataframe.
    df = df.copy()

    # Normalise column names: "  GDP " -> "gdp"
    df.columns = [str(col).strip().lower() for col in df.columns]

    # Figure out which required columns are NOT in the dataset.
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]

    # Valid only when nothing is missing.
    is_valid = len(missing) == 0
    return is_valid, missing, df


# ===========================================================================
# STEP 1 - DATA PREPROCESSING
# ===========================================================================
def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and prepare the raw dataset for analysis and modelling.

    Preprocessing actions (each explained inline below):
        1. Keep only the columns we need          (feature selection)
        2. Convert columns to the correct types   (numbers as numbers)
        3. Handle missing values                  (drop unusable rows)
        4. Remove duplicate rows
        5. Filter to records from 1990 onwards
        6. Sort the data for tidy time-series plots

    NOTE on normalisation / scaling:
        Scaling (StandardScaler) is applied later, *inside* train_model().
        We deliberately keep this returned dataframe in real-world units
        (tonnes, dollars, people) so that the EDA charts and dashboard
        remain human-readable. The scaling requirement is therefore handled
        in STEP 3 as part of the model Pipeline.

    Returns
    -------
    pd.DataFrame : the cleaned dataset, ready for EDA and modelling.
    """
    df = df.copy()

    # --- 1. FEATURE SELECTION -------------------------------------------
    # Keep only the five columns the system works with. Any extra columns
    # in the uploaded file (e.g. 'methane', 'continent') are dropped.
    df = df[REQUIRED_COLUMNS]

    # --- 2. TYPE CONVERSION ---------------------------------------------
    # 'country' should be text; the rest must be numeric.
    # errors="coerce" turns anything non-numeric (e.g. "N/A") into NaN,
    # which we then clean up in the missing-value step below.
    df["country"] = df["country"].astype(str).str.strip()
    for col in ["year", "co2", "gdp", "population"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- 3. HANDLE MISSING VALUES ---------------------------------------
    # A row is only useful if it has all five values. Rows missing any of
    # year / co2 / gdp / population cannot be used for training, so we drop
    # them. (Dropping is safer than guessing values for a climate model.)
    df = df.dropna(subset=REQUIRED_COLUMNS)

    # --- 4. REMOVE DUPLICATE ROWS ---------------------------------------
    # Identical (country, year) records would bias the analysis, so we
    # remove exact duplicates and keep the first occurrence.
    df = df.drop_duplicates()

    # --- 5. FILTER FROM 1990 ONWARDS ------------------------------------
    # 'year' is stored as a float after coercion; cast it back to int and
    # keep only modern, reliable records.
    df["year"] = df["year"].astype(int)
    df = df[df["year"] >= MIN_YEAR]

    # --- 6. SORT FOR TIDY TIME-SERIES -----------------------------------
    # Sorting by country then year makes every line chart draw correctly.
    df = df.sort_values(["country", "year"]).reset_index(drop=True)

    return df


# ===========================================================================
# STEP 2 - EXPLORATORY DATA ANALYSIS (EDA)
# ===========================================================================
def run_eda(df: pd.DataFrame) -> dict:
    """
    Perform automatic Exploratory Data Analysis on the cleaned dataset.

    Produces (returned together in a dictionary):
        1. summary           -> dataset shape, year range, country count
        2. describe          -> statistical summary table (mean, std, ...)
        3. correlation       -> correlation matrix between numeric columns
        4. global_trend      -> total & average CO2 per year (world view)
        5. gdp_vs_co2_corr   -> how strongly GDP relates to CO2
        6. pop_vs_co2_corr   -> how strongly population relates to CO2
        7. top_countries     -> biggest cumulative CO2 emitters

    The Streamlit app turns each of these into a chart or table.
    """
    numeric_cols = ["year", "co2", "gdp", "population"]

    # --- 1. DATASET SUMMARY ---------------------------------------------
    # High-level facts about the dataset that go onto the dashboard.
    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "countries": int(df["country"].nunique()),
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
    }

    # --- 2. STATISTICAL ANALYSIS ----------------------------------------
    # .describe() gives count/mean/std/min/quartiles/max for each column.
    describe = df[numeric_cols].describe().T

    # --- 3. CORRELATION ANALYSIS ----------------------------------------
    # The correlation matrix shows which variables move together.
    # Values close to +1 = strong positive relationship.
    correlation = df[numeric_cols].corr()

    # --- 4. GLOBAL CO2 TREND --------------------------------------------
    # Group every country together by year to see the worldwide picture.
    global_trend = (
        df.groupby("year")
        .agg(total_co2=("co2", "sum"), avg_co2=("co2", "mean"))
        .reset_index()
    )

    # --- 5. GDP vs CO2 RELATIONSHIP -------------------------------------
    # A single number summarising how economic output tracks emissions.
    gdp_vs_co2_corr = float(df["gdp"].corr(df["co2"]))

    # --- 6. POPULATION vs CO2 RELATIONSHIP ------------------------------
    # A single number summarising how population size tracks emissions.
    pop_vs_co2_corr = float(df["population"].corr(df["co2"]))

    # --- 7. TOP CO2 EMITTING COUNTRIES ----------------------------------
    # Cumulative emissions per country, highest first (used for the bar chart).
    top_countries = (
        df.groupby("country")["co2"].sum().sort_values(ascending=False).reset_index()
    )

    # Bundle everything so app.py can pick out whatever it needs.
    return {
        "summary": summary,
        "describe": describe,
        "correlation": correlation,
        "global_trend": global_trend,
        "gdp_vs_co2_corr": gdp_vs_co2_corr,
        "pop_vs_co2_corr": pop_vs_co2_corr,
        "top_countries": top_countries,
    }


# ===========================================================================
# STEP 3 - MULTIPLE AI MODEL TRAINING
# ===========================================================================
def train_models(df: pd.DataFrame):

    """
    Train multiple AI regression models and automatically
    select the best-performing model.

    Models:
    - Linear Regression
    - Random Forest
    - Gradient Boosting
    - Extra Trees
    - XGBoost

    Returns:
    --------
    best_model
    best_model_name
    model_results_df
    df_pred
    """

    df = df.copy()

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    models = {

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
            random_state=42,
            objective="reg:squarederror",
            verbosity=0
        )
    }

    model_results = []

    best_model = None
    best_model_name = None

    best_r2 = -999

    # ==========================================================
    # TRAIN ALL MODELS
    # ==========================================================
    for model_name, model in models.items():

        pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", model)
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        r2 = r2_score(y_test, predictions)

        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        model_results.append({
            "Model": model_name,
            "R2": round(r2, 4),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4)
        })

        # ======================================================
        # BEST MODEL SELECTION
        # ======================================================
        if r2 > best_r2:

            best_r2 = r2
            best_model = pipeline
            best_model_name = model_name

    # ==========================================================
    # GENERATE PREDICTIONS USING BEST MODEL
    # ==========================================================
    df["predicted_co2"] = best_model.predict(X)

    model_results_df = pd.DataFrame(model_results)

    metrics = {
        "best_model_name": best_model_name,
        "best_r2": float(best_r2)
    }

    return (
        best_model,
        best_model_name,
        metrics,
        model_results_df,
        df
    )


# ===========================================================================
# STEP 4 - FUTURE CO2 PREDICTION (e.g. 2030, 2040)
# ===========================================================================
def predict_future(df: pd.DataFrame, model, future_years=(2030, 2040)) -> pd.DataFrame:
    """
    Forecast CO2 emissions for future years such as 2030 and 2040.

    The challenge
    -------------
    To predict future CO2 the model needs future 'gdp' and 'population'
    values - but those do not exist yet. So for EACH country we:
        1. Fit a simple linear trend of  gdp ~ year   and  population ~ year
           using that country's own history.
        2. Project those trends forward to the requested future years.
        3. Feed the projected year/gdp/population into the trained CO2 model.

    Returns
    -------
    pd.DataFrame with columns:
        country, year, gdp, population, predicted_co2, data_type
    where data_type is always 'forecast' for these rows.
    """
    future_rows = []

    # Work through one country at a time so each gets its own trend lines.
    for country, group in df.groupby("country"):
        # A country needs at least 2 historical points to draw a trend line.
        if len(group) < 2:
            continue

        years = group["year"].values.reshape(-1, 1)

        # Tiny helper: fit year -> value and predict for the future years.
        def project(values):
            trend = LinearRegression()
            trend.fit(years, values)
            preds = trend.predict(np.array(future_years).reshape(-1, 1))
            # GDP and population can never be negative - clip at 0.
            return np.clip(preds, 0, None)

        gdp_future = project(group["gdp"].values)
        pop_future = project(group["population"].values)

        # Build one future row per requested year for this country.
        for i, fyear in enumerate(future_years):
            future_rows.append(
                {
                    "country": country,
                    "year": int(fyear),
                    "gdp": float(gdp_future[i]),
                    "population": float(pop_future[i]),
                }
            )

    # Edge case: not enough data anywhere to forecast.
    if not future_rows:
        return pd.DataFrame(
            columns=["country", "year", "gdp", "population", "predicted_co2", "data_type"]
        )

    future_df = pd.DataFrame(future_rows)

    # Use the trained CO2 model to predict emissions for the projected inputs.
    future_df["predicted_co2"] = model.predict(future_df[FEATURE_COLUMNS])

    # CO2 predictions should not be negative either.
    future_df["predicted_co2"] = future_df["predicted_co2"].clip(lower=0)

    # Tag these rows so the dashboard can tell history vs forecast apart.
    future_df["data_type"] = "forecast"
    return future_df


# ===========================================================================
# STEP 5 - PROCESSED CSV GENERATION
# ===========================================================================
def build_processed_dataframe(df_pred: pd.DataFrame, future_df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine historical (with model predictions) and future forecast data
    into ONE tidy dataframe. app.py saves this as 'processed_predicted_co2.csv'.

    Output columns:
        country, year, co2, gdp, population,
        predicted_co2, data_type ('historical' or 'forecast')
    """
    # Historical part: real data + the model's predicted_co2 column.
    historical = df_pred.copy()
    historical["data_type"] = "historical"

    # Future part already has predicted_co2 but no real 'co2' measurement.
    future = future_df.copy()
    if not future.empty:
        future["co2"] = np.nan  # there is no measured value for the future

    # Stack the two parts on top of each other.
    combined = pd.concat([historical, future], ignore_index=True)

    # Keep a clean, predictable column order.
    column_order = [
        "country", "year", "co2", "gdp", "population",
        "predicted_co2", "data_type",
    ]
    combined = combined[column_order]
    combined = combined.sort_values(["country", "year"]).reset_index(drop=True)
    return combined


# ===========================================================================
# STEP 6 - AI CLIMATE INSIGHT GENERATION
# ===========================================================================
def generate_insights(
    eda_results: dict,
    future_df: pd.DataFrame,
    metrics: dict,
    best_model_name: str
):

    insights = []

    global_trend = eda_results["global_trend"]

    gdp_corr = eda_results["gdp_vs_co2_corr"]

    pop_corr = eda_results["pop_vs_co2_corr"]

    summary = eda_results["summary"]

    # ==========================================================
    # GLOBAL TREND ANALYSIS
    # ==========================================================
    first_year_co2 = global_trend["total_co2"].iloc[0]

    last_year_co2 = global_trend["total_co2"].iloc[-1]

    # Prevent division-by-zero crash
    if first_year_co2 != 0:

        pct_change = (
            ((last_year_co2 - first_year_co2) / first_year_co2) * 100
        )

    else:
        pct_change = 0

    trend = "increasing" if pct_change > 0 else "decreasing"

    insights.append(
        f"Global CO₂ emissions show an overall "
        f"{trend} trend of approximately "
        f"{abs(pct_change):.2f}% between "
        f"{summary['year_min']} and "
        f"{summary['year_max']}."
    )

    # ==========================================================
    # GDP RELATIONSHIP ANALYSIS
    # ==========================================================
    if gdp_corr >= 0.7:

        gdp_text = (
            "a strong positive relationship"
        )

    elif gdp_corr >= 0.3:

        gdp_text = (
            "a moderate positive relationship"
        )

    elif gdp_corr >= 0:

        gdp_text = (
            "a weak positive relationship"
        )

    else:

        gdp_text = (
            "a negative relationship"
        )

    insights.append(
        f"GDP and CO₂ emissions show "
        f"{gdp_text} "
        f"(correlation = {gdp_corr:.2f}). "
        f"This suggests that economic growth "
        f"significantly impacts emission levels."
    )

    # ==========================================================
    # POPULATION RELATIONSHIP ANALYSIS
    # ==========================================================
    if pop_corr >= 0.7:

        pop_text = (
            "strongly correlated"
        )

    elif pop_corr >= 0.3:

        pop_text = (
            "moderately correlated"
        )

    else:

        pop_text = (
            "weakly correlated"
        )

    insights.append(
        f"Population growth is "
        f"{pop_text} with CO₂ emissions "
        f"(correlation = {pop_corr:.2f}), "
        f"indicating increasing environmental "
        f"pressure with rising population."
    )

    # ==========================================================
    # FUTURE PREDICTION ANALYSIS
    # ==========================================================
    if not future_df.empty:

        future_total = (
            future_df["predicted_co2"].sum()
        )

        avg_future = (
            future_df["predicted_co2"].mean()
        )

        if future_total > 100000:

            insights.append(
                "Future predicted emissions indicate "
                "high climate risk and major "
                "sustainability concerns."
            )

        elif future_total > 50000:

            insights.append(
                "Future emissions indicate moderate "
                "climate risk that requires policy "
                "intervention."
            )

        else:

            insights.append(
                "Predicted future emissions remain "
                "relatively controlled compared to "
                "historical trends."
            )

        insights.append(
            f"The average predicted future CO₂ "
            f"emission is approximately "
            f"{avg_future:,.2f}."
        )

    # ==========================================================
    # BEST MODEL INSIGHT
    # ==========================================================
    insights.append(
        f"The best-performing AI model was "
        f"{best_model_name} with an "
        f"R² score of "
        f"{metrics['best_r2']:.2f}."
    )

    # ==========================================================
    # CLIMATE ACTION RECOMMENDATION
    # ==========================================================
    insights.append(
        "The analysis suggests that stronger "
        "renewable energy adoption, sustainable "
        "industrial practices, and climate policies "
        "are required to reduce future emission risks."
    )

    return insights

    # ==========================================================
    # GDP RELATIONSHIP
    # ==========================================================
    insights.append(
        f"GDP and CO₂ emissions have a correlation "
        f"score of {gdp_corr:.2f}, indicating that "
        f"economic growth significantly impacts "
        f"emission levels."
    )

    # ==========================================================
    # POPULATION RELATIONSHIP
    # ==========================================================
    insights.append(
        f"Population growth shows a correlation of "
        f"{pop_corr:.2f} with CO₂ emissions, "
        f"indicating increasing environmental pressure."
    )

    # ==========================================================
    # FUTURE PREDICTION ANALYSIS
    # ==========================================================
    if not future_df.empty:

        future_total = future_df["predicted_co2"].sum()

        if future_total > 100000:

            insights.append(
                "Future predicted emissions indicate "
                "high climate risk and sustainability concerns."
            )

        else:

            insights.append(
                "Predicted future emissions remain "
                "moderately controlled."
            )

    # ==========================================================
    # BEST MODEL INSIGHT
    # ==========================================================
    insights.append(
        f"The best-performing AI model was "
        f"{best_model_name} with an R² score of "
        f"{metrics['best_r2']:.2f}."
    )

    # ==========================================================
    # CLIMATE ACTION
    # ==========================================================
    insights.append(
        "The analysis suggests that stronger renewable "
        "energy adoption and sustainable policies are "
        "required to reduce future emission risks."
    )

    return insights

# ===========================================================================
# STEP 7 - DECISION-SUPPORT SUMMARY
# ===========================================================================
def generate_decision_support(eda_results: dict, future_df: pd.DataFrame) -> str:
    """
    Produce the final climate decision-support summary - a single block of
    text aimed at policymakers, researchers and environmental analysts.

    It connects the analysis to real-world action and to UN SDG 13
    (Climate Action).
    """
    global_trend = eda_results["global_trend"]
    summary = eda_results["summary"]

    first_year_co2 = global_trend["total_co2"].iloc[0]
    last_year_co2 = global_trend["total_co2"].iloc[-1]
    rising = last_year_co2 >= first_year_co2

    # Direction of the future forecast (if we have one).
    if not future_df.empty:
        future_total = future_df.groupby("year")["predicted_co2"].sum()
        future_rising = future_total.iloc[-1] >= future_total.iloc[0]
    else:
        future_rising = rising

    text = f"""
### Climate Decision-Support Summary

**1. How emissions are changing.**
Across {summary['countries']} countries and the period
{summary['year_min']}-{summary['year_max']}, the data shows that CO2
emissions have generally been {"rising" if rising else "falling"}. The
trend is closely linked to economic output (GDP) and population growth,
confirming that emissions are driven by the scale of human and industrial
activity.

**2. Future environmental risks.**
The predictive model projects that, on the current trajectory, emissions
are likely to **{"continue increasing" if future_rising else "decline gradually"}**
through 2030 and 2040. {"A continued rise heightens the risk of more frequent extreme weather, rising sea levels, biodiversity loss and threats to food and water security." if future_rising else "A gradual decline reduces these risks, but the pace is unlikely to be fast enough on its own to meet international climate goals."}

**3. Sustainability concerns.**
The strong link between GDP, population and CO2 means that growth-as-usual
is not sustainable. Priorities include accelerating the shift to renewable
energy, improving energy efficiency, decarbonising transport and industry,
and protecting natural carbon sinks such as forests.

**4. Relevance to SDG 13 (Climate Action).**
This analysis directly supports **UN Sustainable Development Goal 13:
Climate Action**. By quantifying historical trends and forecasting future
emissions, the system gives decision-makers an evidence base to set
targets, monitor progress, and design mitigation policies.

**5. Recommended actions for stakeholders.**
- *Policymakers*: use the forecasts to set measurable national emission
  targets and to prioritise high-impact, high-emission sectors.
- *Researchers*: extend the model with additional drivers (energy mix,
  industry, land use) to sharpen the projections.
- *Environmental analysts*: monitor whether real emissions stay below the
  predicted trajectory and flag countries that diverge from their targets.

**Bottom line:** {"Emissions are projected to keep rising, so stronger and faster climate action is urgently needed." if future_rising else "Emissions show signs of slowing, and sustained climate action can turn this into a lasting decline."}
"""
    return text.strip()


# ===========================================================================
# CONVENIENCE WRAPPER - run the whole pipeline in one call
# ===========================================================================
def run_full_pipeline(raw_df: pd.DataFrame, future_years=(2030, 2040)) -> dict:
    """
    Run every step end-to-end. Handy for testing the pipeline on its own
    (see the __main__ block below) and for keeping app.py simple.

    Returns a dictionary with all the artefacts the dashboard needs, OR
    a dictionary with {'valid': False, 'missing': [...]} if validation fails.
    """
    # STEP 0: validate
    is_valid, missing, df = validate_columns(raw_df)
    if not is_valid:
        return {"valid": False, "missing": missing}

    # STEP 1: preprocess
    clean_df = preprocess_data(df)

    # STEP 2: EDA
    eda_results = run_eda(clean_df)

    # STEP 3: MULTIPLE AI MODEL TRAINING

    (
        model,
        best_model_name,
        metrics,
        model_results_df,
        df_pred
    ) = train_models(clean_df)

    # STEP 4: future predictions
    future_df = predict_future(clean_df, model, future_years=future_years)

    # STEP 5: processed CSV dataframe
    processed_df = build_processed_dataframe(df_pred, future_df)

    # STEP 6 & 7: AI insights + decision support
    insights = generate_insights(
            eda_results,
            future_df,
            metrics,
            best_model_name
        )
    decision_support = generate_decision_support(eda_results, future_df)

    return {
        "valid": True,
        "clean_df": clean_df,
        "eda_results": eda_results,
        "model": model,
        "metrics": metrics,
        "df_pred": df_pred,
        "future_df": future_df,
        "processed_df": processed_df,
        "insights": insights,
        "decision_support": decision_support,
        "best_model_name": best_model_name,
        "model_results": model_results_df
    }


# ===========================================================================
# SELF-TEST  -  run "python pipeline.py" to check everything works
# ===========================================================================
if __name__ == "__main__":
    # This block only runs when the file is executed directly. It builds a
    # tiny fake dataset and pushes it through the whole pipeline so you can
    # confirm there are no errors before launching the Streamlit app.
    print("Running pipeline self-test...\n")

    rng = np.random.default_rng(42)
    rows = []
    for country in ["CountryA", "CountryB", "CountryC"]:
        base_pop = rng.integers(10_000_000, 100_000_000)
        base_gdp = rng.integers(1e10, 1e12)
        for year in range(1990, 2023):
            pop = base_pop * (1 + 0.012) ** (year - 1990)
            gdp = base_gdp * (1 + 0.03) ** (year - 1990)
            co2 = gdp / 1e9 * 0.4 + pop / 1e6 * 0.2 + rng.normal(0, 5)
            rows.append([country, year, max(co2, 0), gdp, pop])
    sample = pd.DataFrame(rows, columns=["country", "year", "co2", "gdp", "population"])

    result = run_full_pipeline(sample)
    assert result["valid"], "Validation unexpectedly failed."
    print("Validation: OK")
    print(f"Cleaned rows: {len(result['clean_df'])}")
    print(f"Best Model: {result['best_model_name']}")
    print(f"Best Model R2 score: {result['metrics']['best_r2']:.4f}")
    print(f"Future forecast rows: {len(result['future_df'])}")
    print(f"Processed CSV rows: {len(result['processed_df'])}")
    print(f"Insights generated: {len(result['insights'])}")
    print("\nFirst insight preview:")
    print(" ", result["insights"][0][:160], "...")
    print("\nSelf-test passed - pipeline is working correctly.")
