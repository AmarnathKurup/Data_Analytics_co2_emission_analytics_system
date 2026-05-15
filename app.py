# FINAL UPDATED app.py

"""
============================================================================
app.py  -  MAIN STREAMLIT DASHBOARD
============================================================================
AI-Driven Automated CO2 Emission Analytics and Visualization System
for Climate Decision Support
============================================================================
"""

import io

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import pipeline


# ===========================================================================
# PAGE CONFIGURATION
# ===========================================================================
st.set_page_config(
    page_title="AI CO2 Emission Analytics System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ===========================================================================
# CUSTOM CSS
# ===========================================================================
st.markdown(
    """
    <style>

        /* ==========================================================
           MAIN APP BACKGROUND
        ========================================================== */

        .stApp {
            background-color: #020817;
            color: #dbeafe;
        }

        /* ==========================================================
           GLOBAL TEXT COLORS
        ========================================================== */

        html, body, [class*="css"]  {
            color: #dbeafe !important;
        }

        p, span, div, label {
            color: #dbeafe !important;
        }

        h1, h2, h3, h4, h5, h6 {
            color: #60a5fa !important;
        }

        /* ==========================================================
           TITLES
        ========================================================== */

        .main-title {
            font-size: 2.4rem;
            font-weight: 800;
            color: #60a5fa !important;
        }

        .sub-title {
            font-size: 1rem;
            color: #bfdbfe !important;
        }

        /* ==========================================================
           SECTION HEADERS
        ========================================================== */

        .section-header {
            font-size: 1.35rem;
            font-weight: 700;
            color: #60a5fa !important;
            border-left: 5px solid #3b82f6;
            padding-left: 10px;
            margin-top: 1rem;
            margin-bottom: 0.5rem;
        }

        /* ==========================================================
           METRIC CARDS
        ========================================================== */

        div[data-testid="stMetric"] {
            background: linear-gradient(
                135deg,
                #0f172a 0%,
                #1e293b 100%
            );

            border-radius: 14px;
            padding: 14px;

            border: 1px solid #3b82f6;

            color: #dbeafe !important;
        }

        div[data-testid="stMetricLabel"] {
            color: #93c5fd !important;
        }

        div[data-testid="stMetricValue"] {
            color: #ffffff !important;
        }

        /* ==========================================================
           SIDEBAR
        ========================================================== */

        section[data-testid="stSidebar"] {
            background-color: #111827;
        }

        section[data-testid="stSidebar"] * {
            color: #dbeafe !important;
        }

        /* ==========================================================
           INPUT BOXES
        ========================================================== */

        input, textarea {
            color: white !important;
            background-color: #1e293b !important;
        }

        /* ==========================================================
           BUTTONS
        ========================================================== */

        .stButton>button {

            background-color: #2563eb;
            color: white !important;

            border-radius: 10px;
            border: none;

            padding: 0.5rem 1rem;

            font-weight: 600;
        }

        .stButton>button:hover {
            background-color: #1d4ed8;
            color: white !important;
        }

        /* ==========================================================
           DATAFRAMES
        ========================================================== */

        .stDataFrame {
            color: white !important;
        }

        /* ==========================================================
           TABS
        ========================================================== */

        button[data-baseweb="tab"] {
            color: #dbeafe !important;
        }

        /* ==========================================================
           ALERT BOXES
        ========================================================== */

        .stAlert {
            color: white !important;
        }

        /* ==========================================================
           CAPTIONS
        ========================================================== */

        .stCaption {
            color: #bfdbfe !important;
        }

    </style>
    """,
    unsafe_allow_html=True,
)


# ===========================================================================
# HEADER
# ===========================================================================
st.markdown(
    '<div class="main-title">AI-Driven CO₂ Emission Analytics System</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="sub-title">Automated preprocessing, exploratory analysis, '
    'multi-model AI prediction, visualization and climate decision support '
    'aligned with UN SDG 13.</div>',
    unsafe_allow_html=True,
)

st.write("")


# ===========================================================================
# CACHED PIPELINE
# ===========================================================================
@st.cache_data(show_spinner=False)
def run_pipeline_cached(file_bytes: bytes, file_name: str, future_years: tuple):

    if file_name.lower().endswith((".xlsx", ".xls")):
        raw_df = pd.read_excel(io.BytesIO(file_bytes))
    else:
        raw_df = pd.read_csv(io.BytesIO(file_bytes))

    return pipeline.run_full_pipeline(
        raw_df,
        future_years=future_years
    )


# ===========================================================================
# SIDEBAR
# ===========================================================================
st.sidebar.header("1. Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CO₂ Dataset",
    type=["csv", "xlsx", "xls"]
)


st.sidebar.markdown("---")
st.sidebar.header("2. Forecast Settings")

future_year_options = [2025, 2030, 2035, 2040, 2050]

selected_future_years = st.sidebar.multiselect(
    "Future Forecast Years",
    options=future_year_options,
    default=[2030, 2040]
)

if not selected_future_years:
    selected_future_years = [2030, 2040]


# ===========================================================================
# INITIAL GUIDE
# ===========================================================================
if uploaded_file is None:

    st.info(
        """
        ### Getting Started

        Upload a CSV or Excel dataset containing:

        - country
        - year
        - co2
        - gdp
        - population

        The system will automatically:

        - validate the dataset
        - preprocess the data
        - perform EDA
        - train multiple AI models
        - select the best model
        - predict future CO₂ emissions
        - generate visualizations
        - generate AI climate insights
        - provide climate decision support
        """
    )

    st.stop()


# ===========================================================================
# RUN PIPELINE
# ===========================================================================
with st.spinner("Running AI analytics pipeline..."):

    result = run_pipeline_cached(
        uploaded_file.getvalue(),
        uploaded_file.name,
        tuple(sorted(selected_future_years))
    )


# ===========================================================================
# VALIDATION
# ===========================================================================
if not result["valid"]:

    st.error(
        f"Missing required columns: {result['missing']}"
    )

    st.stop()


# ===========================================================================
# UNPACK RESULTS
# ===========================================================================
clean_df = result["clean_df"]

# TEMP DEBUGGING
st.write(clean_df["co2"].describe())

eda = result["eda_results"]
metrics = result["metrics"]
eda = result["eda_results"]
metrics = result["metrics"]
df_pred = result["df_pred"]
future_df = result["future_df"]
processed_df = result["processed_df"]
insights = result["insights"]
decision_support = result["decision_support"]

best_model_name = result["best_model_name"]
model_results = result["model_results"]


# ===========================================================================
# SUCCESS MESSAGE
# ===========================================================================
st.success(
    f"Dataset processed successfully — "
    f"{eda['summary']['rows']:,} records across "
    f"{eda['summary']['countries']} countries."
)


# ===========================================================================
# FILTERS
# ===========================================================================
st.sidebar.markdown("---")
st.sidebar.header("3. Dashboard Filters")

all_countries = sorted(clean_df["country"].unique())

selected_countries = st.sidebar.multiselect(
    "Countries",
    options=all_countries,
    default=all_countries
)

if not selected_countries:
    selected_countries = all_countries


year_min = int(clean_df["year"].min())
year_max = int(clean_df["year"].max())

selected_year_range = st.sidebar.slider(
    "Year Range",
    min_value=year_min,
    max_value=year_max,
    value=(year_min, year_max)
)


# ===========================================================================
# APPLY FILTERS
# ===========================================================================
mask_hist = (
    df_pred["country"].isin(selected_countries)
    & df_pred["year"].between(*selected_year_range)
)

filtered_hist = df_pred[mask_hist]

filtered_future = future_df[
    future_df["country"].isin(selected_countries)
]


# ===========================================================================
# KPI SECTION
# ===========================================================================
st.markdown(
    '<div class="section-header">Key Performance Indicators</div>',
    unsafe_allow_html=True
)


total_co2 = filtered_hist["co2"].sum()
avg_co2 = filtered_hist["co2"].mean()
future_total = (
    filtered_future["predicted_co2"].sum()
    if not filtered_future.empty else 0
)

country_count = filtered_hist["country"].nunique()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total CO₂", f"{total_co2:,.0f}")
col2.metric("Average CO₂", f"{avg_co2:,.2f}")
col3.metric("Future Predicted CO₂", f"{future_total:,.0f}")
col4.metric("Countries", country_count)

st.markdown("---")


# ===========================================================================
# AI MODEL PERFORMANCE
# ===========================================================================
st.markdown(
    '<div class="section-header">AI Model Performance</div>',
    unsafe_allow_html=True
)

model_col1, model_col2 = st.columns([1, 1])

with model_col1:

    st.success(
        f"Best Performing Model: {best_model_name}"
    )

    st.metric(
        "Best R² Score",
        f"{metrics['best_r2']:.3f}"
    )

with model_col2:

    st.dataframe(
        model_results,
        use_container_width=True
    )


fig_model = px.bar(
    model_results,
    x="Model",
    y="R2",
    color="Model",
    title="AI Model Performance Comparison",
    text="R2"
)

fig_model.update_traces(texttemplate="%{text:.3f}")

fig_model.update_layout(
    yaxis_title="R² Score",
    xaxis_title="AI Models"
)

st.plotly_chart(fig_model, use_container_width=True)


model_csv = model_results.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Model Comparison Results",
    data=model_csv,
    file_name="model_comparison_results.csv",
    mime="text/csv"
)

st.markdown("---")


# ===========================================================================
# SYSTEM WORKFLOW
# ===========================================================================
st.markdown(
    '<div class="section-header">System Workflow</div>',
    unsafe_allow_html=True
)

st.code(
    '''
User Uploads Dataset
        ↓
Automatic Validation
        ↓
Data Preprocessing
        ↓
EDA & Statistical Analysis
        ↓
Multiple AI Model Training
        ↓
Best Model Selection
        ↓
Future CO₂ Prediction
        ↓
Custom User Prediction
        ↓
Automatic Visualization Dashboard
        ↓
AI Insight Generation
        ↓
Climate Decision Support
''',
    language="text"
)

st.markdown("---")


# ===========================================================================
# VISUALIZATION DASHBOARD
# ===========================================================================
st.markdown(
    '<div class="section-header">Visualization Dashboard</div>',
    unsafe_allow_html=True
)


tab1, tab2, tab3, tab4 = st.tabs([
    "Trends & Forecast",
    "Relationships",
    "Countries & Map",
    "Processed Data"
])


# ===========================================================================
# TAB 1
# ===========================================================================
with tab1:

    st.subheader("Global CO₂ Trend")

    global_trend = (
        filtered_hist.groupby("year")["co2"]
        .sum()
        .reset_index()
    )

    fig1 = px.line(
        global_trend,
        x="year",
        y="co2",
        markers=True,
        title="Historical CO₂ Emissions"
    )

    st.plotly_chart(fig1, use_container_width=True)


    st.subheader("Predicted Future CO₂ Trend")

    if not filtered_future.empty:

        future_trend = (
            filtered_future.groupby("year")["predicted_co2"]
            .sum()
            .reset_index()
        )

        fig2 = px.bar(
            future_trend,
            x="year",
            y="predicted_co2",
            title="Future CO₂ Predictions"
        )

        st.plotly_chart(fig2, use_container_width=True)


    st.subheader("Actual vs Predicted CO₂")

    compare_df = (
        filtered_hist.groupby("year")[["co2", "predicted_co2"]]
        .sum()
        .reset_index()
    )

    fig3 = go.Figure()

    fig3.add_trace(go.Scatter(
        x=compare_df["year"],
        y=compare_df["co2"],
        mode="lines+markers",
        name="Actual CO₂"
    ))

    fig3.add_trace(go.Scatter(
        x=compare_df["year"],
        y=compare_df["predicted_co2"],
        mode="lines+markers",
        name="Predicted CO₂"
    ))

    st.plotly_chart(fig3, use_container_width=True)


# ===========================================================================
# TAB 2
# ===========================================================================
with tab2:

    st.subheader("GDP vs CO₂")

    fig4 = px.scatter(
        filtered_hist,
        x="gdp",
        y="co2",
        color="country",
        title=f"GDP vs CO₂ (corr={eda['gdp_vs_co2_corr']:.2f})"
    )

    st.plotly_chart(fig4, use_container_width=True)


    st.subheader("Population vs CO₂")

    fig5 = px.scatter(
        filtered_hist,
        x="population",
        y="co2",
        color="country",
        title=f"Population vs CO₂ (corr={eda['pop_vs_co2_corr']:.2f})"
    )

    st.plotly_chart(fig5, use_container_width=True)


    st.subheader("Correlation Heatmap")

    fig_corr = px.imshow(
        eda["correlation"],
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1
    )

    st.plotly_chart(fig_corr, use_container_width=True)


# ===========================================================================
# TAB 3
# ===========================================================================
with tab3:

    st.subheader("Top CO₂ Emitting Countries")

    top_countries = (
        filtered_hist.groupby("country")["co2"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )

    fig6 = px.bar(
        top_countries.head(15),
        x="co2",
        y="country",
        orientation="h",
        color="co2",
        color_continuous_scale="Reds"
    )

    st.plotly_chart(fig6, use_container_width=True)


    st.subheader("Country-wise CO₂ Map")

    map_df = (
        filtered_hist.groupby("country")["co2"]
        .sum()
        .reset_index()
    )

    fig7 = px.choropleth(
        map_df,
        locations="country",
        locationmode="country names",
        color="co2",
        color_continuous_scale="Reds"
    )

    st.plotly_chart(fig7, use_container_width=True)


# ===========================================================================
# TAB 4
# ===========================================================================
with tab4:

    st.subheader("Statistical Summary")

    st.dataframe(
        eda["describe"].style.format("{:,.2f}"),
        use_container_width=True
    )


    st.subheader("Processed Dataset Preview")

    st.dataframe(
        processed_df.head(51),
        use_container_width=True
    )


st.markdown("---")


# ===========================================================================
# CUSTOM AI PREDICTION
# ===========================================================================
st.markdown(
    '<div class="section-header">Custom CO₂ Prediction</div>',
    unsafe_allow_html=True
)

pred1, pred2, pred3 = st.columns(3)

with pred1:

    custom_year = st.number_input(
        "Year",
        min_value=2025,
        max_value=2100,
        value=2035
    )

with pred2:

    custom_gdp = st.number_input(
        "GDP",
        min_value=0.0,
        value=1000000000.0
    )

with pred3:

    custom_population = st.number_input(
        "Population",
        min_value=0.0,
        value=50000000.0
    )


if st.button("Predict CO₂ Emission"):

    custom_input = pd.DataFrame({
        "year": [custom_year],
        "gdp": [custom_gdp],
        "population": [custom_population]
    })

    predicted_value = max(
        result["model"].predict(custom_input)[0],
        0
    )

    st.success(
        f"Predicted CO₂ Emission: {predicted_value:,.2f}"
    )


    # ======================================================
    # DYNAMIC RISK CLASSIFICATION
    # ======================================================

    low_threshold = clean_df["co2"].quantile(0.50)

    high_threshold = clean_df["co2"].quantile(0.85)

    if predicted_value < low_threshold:

        risk = "Low Climate Risk"

        interpretation = (
            "The predicted emission level appears "
            "environmentally manageable."
        )

    elif predicted_value < high_threshold:

        risk = "Moderate Climate Risk"

        interpretation = (
            "The predicted emission level indicates "
            "moderate environmental pressure."
        )

    else:

        risk = "High Climate Risk"

        interpretation = (
            "The predicted emission level indicates "
            "serious sustainability and climate concerns."
        )

    st.warning(f"Risk Level: {risk}")

    st.info(interpretation)

    st.caption(
        f'''
        Dynamic Risk Thresholds:
        Low < {low_threshold:.2f}
        Moderate < {high_threshold:.2f}
        High ≥ {high_threshold:.2f}
        '''
    )

st.markdown("---")


# ===========================================================================
# DOWNLOAD CSV
# ===========================================================================
st.markdown(
    '<div class="section-header">Processed CSV File</div>',
    unsafe_allow_html=True
)

csv_bytes = processed_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download processed_predicted_co2.csv",
    data=csv_bytes,
    file_name="processed_predicted_co2.csv",
    mime="text/csv"
)

st.markdown("---")


# ===========================================================================
# AI INSIGHTS
# ===========================================================================
st.markdown(
    '<div class="section-header">AI Climate Insights</div>',
    unsafe_allow_html=True
)

for insight in insights:
    st.markdown(f"- {insight}")

st.markdown("---")


# ===========================================================================
# DECISION SUPPORT
# ===========================================================================
st.markdown(
    '<div class="section-header">Climate Decision Support</div>',
    unsafe_allow_html=True
)

st.markdown(decision_support)

st.markdown("---")


# ===========================================================================
# FOOTER
# ===========================================================================
st.caption(
    "AI-Driven Automated CO₂ Emission Analytics and Visualization System "
    "for Climate Decision Support | Built with Python, Streamlit, "
    "scikit-learn, XGBoost and Plotly | Supports UN SDG 13"
)

