"""
Two cross-sections (2011 and 2024): log GDP vs life satisfaction trendlines,
then residuals against the prior 13 years of annualised GDP growth.

Growth windows (non-overlapping):
  2011 cross-section: 1998–2011
  2024 cross-section: 2011–2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

gdp = pd.read_csv("data/gdp-per-capita-worldbank/gdp-per-capita-worldbank.csv")
gdp = gdp.rename(columns={"GDP per capita": "gdp", "World region according to OWID": "region"})
whr = pd.read_csv("data/happiness-cantril-ladder/happiness-cantril-ladder.csv")
whr = whr.rename(columns={"Self-reported life satisfaction": "life_sat"})

gdp_wide = gdp.pivot_table(index=["Code", "Entity", "region"], columns="Year", values="gdp").reset_index()

REGION_COLORS = {
    "Africa":        "#e08214",
    "Asia":          "#2c7bb6",
    "Europe":        "#1a9641",
    "North America": "#d7191c",
    "South America": "#7b3294",
    "Oceania":       "#636363",
}

def rcolor(r):
    for key, c in REGION_COLORS.items():
        if isinstance(r, str) and key in r:
            return c
    return "#aaaaaa"

# ---------------------------------------------------------------------------
# Build each cross-section
# ---------------------------------------------------------------------------

specs = [
    {"cross": 2011, "base": 1998, "label": "2011", "growth_label": "1998–2011"},
    {"cross": 2024, "base": 2011, "label": "2024", "growth_label": "2011–2024"},
]

frames = []
for s in specs:
    cy, by = s["cross"], s["base"]
    whr_yr = whr[whr["Year"] == cy][["Code", "life_sat"]]
    df = whr_yr.merge(gdp_wide[["Code", "Entity", "region", cy, by]], on="Code", how="inner")
    df = df.dropna(subset=["life_sat", cy, by])
    df = df[(df[cy] > 0) & (df[by] > 0)]
    df["log_gdp"] = np.log(df[cy])
    df["growth_13yr"] = ((df[cy] / df[by]) ** (1 / 13) - 1) * 100
    df["cross_year"] = s["label"]
    df["growth_label"] = s["growth_label"]
    df["color"] = df["region"].apply(rcolor)

    # Per-year OLS level fit → residuals
    sl, ic, r, _, _ = stats.linregress(df["log_gdp"], df["life_sat"])
    df["fitted"] = ic + sl * df["log_gdp"]
    df["resid"] = df["life_sat"] - df["fitted"]
    df["ols_slope"] = sl
    df["ols_r2"] = r ** 2

    frames.append(df)
    print(f"{cy}: N={len(df)}, log-GDP β={sl:.3f}, R²={r**2:.3f}")

# ---------------------------------------------------------------------------
# Chart 1: side-by-side log GDP vs life satisfaction
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

for ax, df in zip(axes, frames):
    cy = df["cross_year"].iloc[0]
    sl = df["ols_slope"].iloc[0]
    r2 = df["ols_r2"].iloc[0]

    ax.scatter(df["log_gdp"], df["life_sat"],
               c=df["color"], s=22, alpha=0.75, linewidths=0.3, edgecolors="white")

    xr = np.linspace(df["log_gdp"].min(), df["log_gdp"].max(), 200)
    ic = (df["life_sat"] - sl * df["log_gdp"]).mean()
    ax.plot(xr, ic + sl * xr, color="black", lw=1.6, ls="--")

    ax.set_xlabel("Log GDP per capita (2021 int'l $, PPP)", fontsize=12)
    ax.set_title(f"{cy}  |  β={sl:.3f}, R²={r2:.2f}", fontsize=13, fontweight="bold")
    ax.grid(axis="both", ls="--", alpha=0.35)

axes[0].set_ylabel("Life satisfaction (Cantril ladder, 0–10)", fontsize=12)

import matplotlib.patches as mpatches
patches = [mpatches.Patch(color=c, label=r) for r, c in REGION_COLORS.items()]
axes[1].legend(handles=patches, fontsize=8, framealpha=0.9, loc="upper left")

fig.suptitle("Life satisfaction vs log GDP per capita: 2011 and 2024 cross-sections",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("output/06_log_gdp_two_years.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 06_log_gdp_two_years.png")

# ---------------------------------------------------------------------------
# Chart 2: side-by-side residuals vs 13-year growth
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

for ax, df in zip(axes, frames):
    cy = df["cross_year"].iloc[0]
    gl = df["growth_label"].iloc[0]

    ax.scatter(df["growth_13yr"], df["resid"],
               c=df["color"], s=22, alpha=0.75, linewidths=0.3, edgecolors="white")
    ax.axhline(0, color="grey", lw=0.8, alpha=0.4)

    sl, ic, r, p, _ = stats.linregress(df["growth_13yr"], df["resid"])
    xr = np.linspace(df["growth_13yr"].min(), df["growth_13yr"].max(), 200)
    ax.plot(xr, ic + sl * xr, color="black", lw=1.6, ls="--")

    ax.set_xlabel(f"Annualised GDP per capita growth, {gl} (%)", fontsize=12)
    ax.set_title(f"{cy}  |  β={sl:.3f}, R²={r**2:.2f}, p={p:.3f}", fontsize=13, fontweight="bold")
    ax.grid(axis="both", ls="--", alpha=0.35)
    print(f"Resid vs 13yr growth ({cy}): β={sl:.3f}, R²={r**2:.3f}, p={p:.4f}, N={len(df)}")

axes[0].set_ylabel("Life satisfaction residual\n(after partialling out log GDP level)", fontsize=12)

axes[1].legend(handles=patches, fontsize=8, framealpha=0.9, loc="upper left")

fig.suptitle("Life satisfaction residual vs prior 13-year GDP growth: 2011 and 2024",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("output/07_resid_vs_growth13yr_two_years.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 07_resid_vs_growth13yr_two_years.png")
