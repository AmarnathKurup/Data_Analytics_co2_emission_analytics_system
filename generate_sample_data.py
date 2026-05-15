"""
============================================================================
generate_sample_data.py
============================================================================
Creates a realistic SAMPLE CO2 emissions dataset so you can test the whole
system immediately - without having to hunt for a real dataset first.

Run it with:
    python generate_sample_data.py

It produces:  sample_co2_dataset.csv
with the five columns the system requires:
    country, year, co2, gdp, population

The numbers are synthetic but follow believable patterns (economies and
populations grow over time, and CO2 roughly tracks GDP + population).
============================================================================
"""

import numpy as np
import pandas as pd

# A reproducible random generator so the file is identical every run.
rng = np.random.default_rng(2024)

# A small set of countries with rough, plausible starting points.
# Format: name -> (start_population, start_gdp_usd, co2_intensity_factor)
COUNTRIES = {
    "United States":   (250_000_000, 6.0e12, 0.95),
    "China":           (1_150_000_000, 4.0e11, 1.20),
    "India":           (870_000_000, 3.2e11, 0.70),
    "Germany":         (79_000_000, 1.6e12, 0.60),
    "Brazil":          (150_000_000, 5.0e11, 0.45),
    "Japan":           (123_000_000, 3.1e12, 0.55),
    "United Kingdom":  (57_000_000, 1.1e12, 0.50),
    "Canada":          (28_000_000, 6.0e11, 0.85),
    "Australia":       (17_000_000, 3.1e11, 0.90),
    "South Africa":    (38_000_000, 1.4e11, 0.80),
}

START_YEAR = 1990
END_YEAR = 2022

rows = []
for country, (start_pop, start_gdp, intensity) in COUNTRIES.items():
    # Each country gets slightly different yearly growth rates.
    pop_growth = rng.uniform(0.004, 0.018)   # population grows 0.4%-1.8% / yr
    gdp_growth = rng.uniform(0.015, 0.055)   # GDP grows 1.5%-5.5% / yr

    for year in range(START_YEAR, END_YEAR + 1):
        years_elapsed = year - START_YEAR

        # Compound-growth formulas for population and GDP.
        population = start_pop * (1 + pop_growth) ** years_elapsed
        gdp = start_gdp * (1 + gdp_growth) ** years_elapsed

        # CO2 (million tonnes) modelled as a mix of GDP and population,
        # scaled by the country's carbon intensity, plus a little noise.
        co2 = (
            (gdp / 1e12) * 250 * intensity
            + (population / 1e6) * 0.9 * intensity
            + rng.normal(0, 8)
        )
        co2 = max(co2, 0)  # emissions can't be negative

        rows.append(
            {
                "country": country,
                "year": year,
                "co2": round(co2, 2),
                "gdp": round(gdp, 2),
                "population": int(population),
            }
        )

# Build the dataframe and sprinkle in a few realistic data-quality issues
# (missing values + a duplicate row) so the preprocessing step has work to do.
df = pd.DataFrame(rows)

# Insert a handful of missing values at random positions.
for _ in range(8):
    r = rng.integers(0, len(df))
    c = rng.choice(["co2", "gdp", "population"])
    df.loc[r, c] = np.nan

# Add one duplicate row.
df = pd.concat([df, df.iloc[[10]]], ignore_index=True)

# Save to CSV in the current folder.
output_path = "sample_co2_dataset.csv"
df.to_csv(output_path, index=False)

print(f"Sample dataset created: {output_path}")
print(f"  Rows: {len(df)}  |  Countries: {df['country'].nunique()}  |  "
      f"Years: {df['year'].min()}-{df['year'].max()}")
print("  Upload this file in the Streamlit dashboard to test the system.")
