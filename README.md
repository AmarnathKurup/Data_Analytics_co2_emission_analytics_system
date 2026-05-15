# AI-Driven Automated CO₂ Emission Analytics and Visualization System for Climate Decision Support

An end-to-end Python + Streamlit system that takes a raw CO₂ emissions
dataset and automatically validates it, cleans it, analyses it, trains a
machine-learning model, forecasts future emissions, generates an interactive
dashboard, and produces AI-style climate insights and a decision-support
summary.

The project is aligned with **UN Sustainable Development Goal 13: Climate Action**.

---

## What the system does

```
User uploads dataset
        ↓
Automatic validation        →  checks required columns exist
        ↓
Automatic preprocessing     →  missing values, duplicates, 1990+ filter, scaling
        ↓
EDA & statistical analysis  →  summary, correlation, trends, GDP/population links
        ↓
AI predictive modelling     →  Linear Regression (year, gdp, population → co2)
        ↓
CSV generation              →  processed_predicted_co2.csv (history + forecasts)
        ↓
Visualization dashboard     →  8 interactive charts + KPI cards + filters
        ↓
AI climate insights         →  4–5 auto-generated analytical paragraphs
        ↓
Decision support            →  final summary for policymakers & researchers
```

---

## Project files

| File | Purpose |
|------|---------|
| `app.py` | Main Streamlit dashboard (the front-end / UI). |
| `pipeline.py` | Core data-science engine: validation, preprocessing, EDA, ML model, forecasting, insights. |
| `generate_sample_data.py` | Creates `sample_co2_dataset.csv` so you can test the system right away. |
| `requirements.txt` | All Python dependencies. |
| `README.md` | This file. |

The code is heavily commented and organised into clearly labelled sections,
so it is beginner-friendly and presentation-ready.

---

## Dataset requirements

The uploaded CSV or Excel file **must** contain these five columns
(column names are case-insensitive):

- `country`
- `year`
- `co2`
- `gdp`
- `population`

If any required column is missing, the system shows a clear error message
and stops safely.

---

## How to run it locally

1. **Install the dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Create a sample dataset to test with**
   ```bash
   python generate_sample_data.py
   ```
   This produces `sample_co2_dataset.csv`.

3. **(Optional) Run the pipeline self-test** — confirms the data-science
   logic works before launching the app:
   ```bash
   python pipeline.py
   ```

4. **Launch the dashboard**
   ```bash
   streamlit run app.py
   ```
   Your browser opens automatically (usually at `http://localhost:8501`).

5. In the sidebar, **upload your dataset** (or the generated sample file)
   and the dashboard builds itself automatically.

---

## How to run it in Google Colab

Streamlit needs a small tunnel to be viewable from Colab. In a Colab cell:

```python
# 1. Install dependencies
!pip install -r requirements.txt
!npm install -g localtunnel

# 2. Generate sample data (optional)
!python generate_sample_data.py

# 3. Launch Streamlit in the background and open a public URL
!streamlit run app.py &>/content/logs.txt &
!npx localtunnel --port 8501
```

Click the `localtunnel` URL that appears. (The password it asks for is the
public IP shown by `!curl ipv4.icanhazip.com`.)

> You can also run `pipeline.py` and `generate_sample_data.py` directly in
> Colab cells without any tunnel — only the Streamlit dashboard needs one.

---

## Dashboard features

**KPI cards** — Total CO₂, Average CO₂, Predicted CO₂, Countries analysed,
plus model accuracy (R², MAE, RMSE).

**8 interactive visualizations**
1. Global CO₂ Trend line chart
2. Predicted CO₂ Trend chart
3. Actual vs Predicted CO₂ comparison
4. GDP vs CO₂ scatter plot
5. Population vs CO₂ scatter plot
6. Top CO₂ emitting countries bar chart
7. Country-wise CO₂ choropleth map
8. Correlation heatmap

**Interactive controls** — country multi-select filter, year-range slider,
and a forecast-year selector. Every chart updates dynamically.

**Outputs** — a downloadable `processed_predicted_co2.csv`, automatically
generated climate insights, and a full decision-support summary.

---

## The machine-learning model

- **Algorithm:** Linear Regression (scikit-learn).
- **Features:** `year`, `gdp`, `population`.
- **Target:** `co2`.
- **Pipeline:** `StandardScaler` → `LinearRegression` (the scaler handles
  the normalisation/scaling step).
- **Evaluation:** 80/20 train/test split, scored with R², MAE and RMSE.
- **Future forecasting:** for each country, GDP and population are projected
  forward with their own linear trends, then fed into the trained model to
  predict CO₂ for future years (e.g. 2030 and 2040).

---

## Notes

- The "AI insights" and "decision support" text is generated automatically
  from the real analysis results (automated natural-language generation),
  so it changes with every dataset and needs no external API or internet
  connection.
- A good public dataset to try is *Our World in Data – CO₂ and Greenhouse
  Gas Emissions* (it already contains `country`, `year`, `co2`, `gdp` and
  `population` columns).
