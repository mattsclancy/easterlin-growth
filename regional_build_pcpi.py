"""
Build regional real per capita personal income series (2017 $) for the
9 US Census divisions, using BEA SAINC1 state personal income + population
data and the FRED GDP deflator.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = "data/regional"
OUT_DIR  = "output"

# ---------------------------------------------------------------------------
# Region definitions (Census divisions)
# ---------------------------------------------------------------------------

REGIONS = {
    "New England":          ["Connecticut", "Maine", "Massachusetts", "New Hampshire", "Rhode Island", "Vermont"],
    "Middle Atlantic":      ["New Jersey", "New York", "Pennsylvania"],
    "East North Central":   ["Illinois", "Indiana", "Michigan", "Ohio", "Wisconsin"],
    "West North Central":   ["Iowa", "Kansas", "Minnesota", "Missouri", "Nebraska", "North Dakota", "South Dakota"],
    "South Atlantic":       ["Delaware", "District of Columbia", "Florida", "Georgia", "Maryland",
                             "North Carolina", "South Carolina", "Virginia", "West Virginia"],
    "East South Central":   ["Alabama", "Kentucky", "Mississippi", "Tennessee"],
    "West South Central":   ["Arkansas", "Louisiana", "Oklahoma", "Texas"],
    "Mountain":             ["Arizona", "Colorado", "Idaho", "Montana", "Nevada", "New Mexico", "Utah", "Wyoming"],
    "Pacific":              ["Alaska", "California", "Hawaii", "Oregon", "Washington"],
}

state_to_region = {s: r for r, states in REGIONS.items() for s in states}

# ---------------------------------------------------------------------------
# Load BEA data
# ---------------------------------------------------------------------------

tbl = pd.read_csv(f"{DATA_DIR}/Table.csv", skiprows=3,
                  na_values=["(NA)", "(D)", "(T)"])

# Strip asterisks from state names (Alaska *, Hawaii *)
tbl["GeoName"] = tbl["GeoName"].str.replace(r"\s*\*$", "", regex=True).str.strip()

# Keep only state rows (exclude US total 00000)
tbl = tbl[tbl["GeoFIPS"].astype(str) != "00000"].copy()

# Keep only states in our region map
tbl = tbl[tbl["GeoName"].isin(state_to_region)].copy()
tbl["region"] = tbl["GeoName"].map(state_to_region)

# Year columns
year_cols = [c for c in tbl.columns if c.isdigit()]
years     = [int(c) for c in year_cols]

# Separate income (LineCode=1) and population (LineCode=2)
income = tbl[tbl["LineCode"] == 1].set_index(["GeoName", "region"])[year_cols]
popn   = tbl[tbl["LineCode"] == 2].set_index(["GeoName", "region"])[year_cols]

# Convert to numeric
income = income.apply(pd.to_numeric, errors="coerce")
popn   = popn.apply(pd.to_numeric, errors="coerce")

# ---------------------------------------------------------------------------
# Aggregate to Census divisions
# ---------------------------------------------------------------------------

# Income is in millions of dollars → multiply by 1e6 for dollars
income_reg = income.groupby("region").sum() * 1e6   # dollars
popn_reg   = popn.groupby("region").sum()            # persons

# Nominal per capita personal income
nominal_pcpi = income_reg.div(popn_reg)  # dollars per person

# Melt to long format
nominal_long = (
    nominal_pcpi.T
    .reset_index()
    .rename(columns={"index": "year"})
    .melt(id_vars="year", var_name="region", value_name="nominal_pcpi")
)
nominal_long["year"] = nominal_long["year"].astype(int)

# ---------------------------------------------------------------------------
# Load GDP deflator (2017 = 100)
# ---------------------------------------------------------------------------

gdpdef = pd.read_csv(f"{DATA_DIR}/GDPDEF.csv")
gdpdef["year"] = pd.to_datetime(gdpdef["observation_date"]).dt.year
gdpdef = gdpdef[["year", "GDPDEF"]].copy()

# ---------------------------------------------------------------------------
# Compute real per capita personal income (2017 $)
# ---------------------------------------------------------------------------

df = nominal_long.merge(gdpdef, on="year", how="left")
df["real_pcpi"] = df["nominal_pcpi"] / (df["GDPDEF"] / 100)

# Restrict to years with deflator coverage
df = df.dropna(subset=["real_pcpi"])

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

out = df[["year", "region", "nominal_pcpi", "GDPDEF", "real_pcpi"]].sort_values(["region", "year"])
out.to_csv(f"{OUT_DIR}/regional_real_pcpi.csv", index=False, float_format="%.2f")
print(f"Saved: regional_real_pcpi.csv  ({len(out)} rows, {out.year.min()}–{out.year.max()})")

# Quick check: 2019 levels sorted
print("\n--- Real per capita personal income, 2019 (2017 $) ---")
print(
    df[df["year"] == 2019][["region", "real_pcpi"]]
    .sort_values("real_pcpi", ascending=False)
    .to_string(index=False, float_format="%.0f")
)

# ---------------------------------------------------------------------------
# Chart: real per capita personal income by Census division, 1972–2024
# ---------------------------------------------------------------------------

COLORS = {
    "New England":          "#1f78b4",
    "Middle Atlantic":      "#a6cee3",
    "East North Central":   "#33a02c",
    "West North Central":   "#b2df8a",
    "South Atlantic":       "#e31a1c",
    "East South Central":   "#fb9a99",
    "West South Central":   "#ff7f00",
    "Mountain":             "#6a3d9a",
    "Pacific":              "#cab2d6",
}

plot_df = df[(df["year"] >= 1972) & (df["year"] <= 2024)]

fig, ax = plt.subplots(figsize=(11, 6))
for region, grp in plot_df.groupby("region"):
    grp = grp.sort_values("year")
    ax.plot(grp["year"], grp["real_pcpi"] / 1000,
            color=COLORS[region], lw=2.2, label=region)

ax.set_xlabel("Year", fontsize=12)
ax.set_ylabel("Real per capita personal income (thousands, 2017 $)", fontsize=12)
ax.set_title("Real per capita personal income by US Census division, 1972–2024",
             fontsize=13, fontweight="bold")
ax.legend(fontsize=8.5, framealpha=0.9, ncol=2)
ax.grid(axis="y", ls="--", alpha=0.4)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/regional_real_pcpi.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved: regional_real_pcpi.png")
