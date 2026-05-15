def generate_dynamic_insights(
    eda_results,
    metrics,
    best_model_name,
    future_df
):

    insights = []

    r2 = metrics["R2"].max()

    insights.append(
        f"The best performing AI model was {best_model_name} "
        f"with an R² score of {r2:.2f}."
    )

    gdp_corr = eda_results["gdp_vs_co2_corr"]

    if gdp_corr > 0.7:
        insights.append(
            "GDP shows a strong positive relationship "
            "with CO₂ emissions."
        )

    pop_corr = eda_results["pop_vs_co2_corr"]

    if pop_corr > 0.6:
        insights.append(
            "Population growth significantly impacts "
            "CO₂ emissions."
        )

    future_total = future_df["predicted_co2"].sum()

    if future_total > 100000:
        insights.append(
            "Future predicted emissions indicate "
            "high climate risk."
        )
    else:
        insights.append(
            "Future predicted emissions remain "
            "moderately controlled."
        )

    insights.append(
        "Sustainable energy transition and "
        "emission reduction policies are recommended."
    )

    return insights


def classify_risk(predicted_co2):

    if predicted_co2 < 100:
        return "Low Risk"

    elif predicted_co2 < 500:
        return "Moderate Risk"

    else:
        return "High Climate Risk"