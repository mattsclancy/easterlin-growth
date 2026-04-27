"""
Cross-sectional analysis: GDP growth and life satisfaction, 2019.

Charts produced:
  1. Life satisfaction vs 10-year annualised GDP growth
  2. Life satisfaction vs log GDP per capita (the level control, with OLS line)
  3. Residual (partialling out log GDP level) vs 1-year GDP growth
  4. Residual vs 3-year GDP growth
  5. Residual vs 15-year GDP growth
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

gdp = pd.read_csv("data/gdp-per-capita-worldbank/gdp-per-capita-worldbank.csv")
whr = pd.read_csv("data/happiness-cantril-ladder/happiness-cantril-ladder.csv")

gdp = gdp.rename(columns={"GDP per capita": "gdp", "World region according to OWID": "region"})
whr = whr.rename(columns={"Self-reported life satisfaction": "life_sat"})

# ---------------------------------------------------------------------------
# Build 2019 cross-section
# ---------------------------------------------------------------------------

CROSS_YEAR = 2019
GROWTH_WINDOWS = {"1yr": 1, "3yr": 3, "10yr": 10, "15yr": 15}

whr19 = whr[whr["Year"] == CROSS_YEAR][["Code", "Entity", "life_sat"]].copy()
gdp_wide = gdp.pivot_table(index=["Code", "Entity", "region"], columns="Year", values="gdp").reset_index()

df = whr19.merge(gdp_wide[["Code", "region"] + list(gdp_wide.columns[3:])], on="Code", how="inner")
df = df.dropna(subset=["life_sat", CROSS_YEAR])
df = df[df[CROSS_YEAR] > 0]

# Annualised growth rates
for label, n in GROWTH_WINDOWS.items():
    base_year = CROSS_YEAR - n
    if base_year in df.columns:
        df[f"growth_{label}"] = ((df[CROSS_YEAR] / df[base_year]) ** (1 / n) - 1) * 100
    else:
        df[f"growth_{label}"] = np.nan

df["log_gdp"] = np.log(df[CROSS_YEAR])

df = df.dropna(subset=["growth_10yr", "growth_1yr", "growth_3yr", "growth_15yr"])
print(f"Countries in final sample: {len(df)}")

# ---------------------------------------------------------------------------
# OLS residuals: partial out log GDP level
# ---------------------------------------------------------------------------

slope, intercept, r, p, _ = stats.linregress(df["log_gdp"], df["life_sat"])
df["fitted"] = intercept + slope * df["log_gdp"]
df["resid"] = df["life_sat"] - df["fitted"]
print(f"Log-GDP trendline: slope={slope:.3f}, R²={r**2:.3f}")

# ---------------------------------------------------------------------------
# Region colours (consistent with prior Easterlin charts)
# ---------------------------------------------------------------------------

REGION_COLORS = {
    "Africa":          "#e08214",
    "Asia":            "#2c7bb6",
    "Europe":          "#1a9641",
    "North America":   "#d7191c",
    "South America":   "#7b3294",
    "Oceania":         "#636363",
}
DEFAULT_COLOR = "#aaaaaa"

def region_color(r):
    for key in REGION_COLORS:
        if isinstance(r, str) and key in r:
            return REGION_COLORS[key]
    return DEFAULT_COLOR

df["color"] = df["region"].apply(region_color)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def add_ols_line(ax, x, y, color="black", lw=1.6):
    mask = np.isfinite(x) & np.isfinite(y)
    slope, intercept, r, p, _ = stats.linregress(x[mask], y[mask])
    xr = np.linspace(x[mask].min(), x[mask].max(), 200)
    ax.plot(xr, intercept + slope * xr, color=color, lw=lw, ls="--")
    return slope, r**2, p


def scatter_base(ax, x, y, colors):
    ax.scatter(x, y, c=colors, s=22, alpha=0.75, linewidths=0.3, edgecolors="white")
    ax.grid(axis="both", ls="--", alpha=0.35)
    ax.axhline(0, color="grey", lw=0.8, ls="-", alpha=0.4)


def legend_patches(ax):
    import matplotlib.patches as mpatches
    patches = [mpatches.Patch(color=c, label=r) for r, c in REGION_COLORS.items()]
    ax.legend(handles=patches, fontsize=8, framealpha=0.9, loc="upper left")

# ---------------------------------------------------------------------------
# Chart 1: Life satisfaction vs 10-year GDP growth
# ---------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))
scatter_base(ax, df["growth_10yr"], df["life_sat"], df["color"])
slope, r2, p = add_ols_line(ax, df["growth_10yr"].values, df["life_sat"].values)
legend_patches(ax)
ax.set_xlabel("Annualised GDP per capita growth, 2009–2019 (%)", fontsize=12)
ax.set_ylabel("Life satisfaction (Cantril ladder, 0–10)", fontsize=12)
ax.set_title(
    f"Life satisfaction vs 10-year GDP growth, 2019 cross-section\n"
    f"OLS: β={slope:.2f}, R²={r2:.2f}, p={p:.3f}",
    fontsize=13, fontweight="bold"
)
plt.tight_layout()
plt.savefig("output/01_sat_vs_growth10yr.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 01_sat_vs_growth10yr.png")

# ---------------------------------------------------------------------------
# Chart 2: Life satisfaction vs log GDP (the level control)
# ---------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))
scatter_base(ax, df["log_gdp"], df["life_sat"], df["color"])
add_ols_line(ax, df["log_gdp"].values, df["life_sat"].values)
legend_patches(ax)
ax.set_xlabel("Log GDP per capita (2021 int'l $, PPP)", fontsize=12)
ax.set_ylabel("Life satisfaction (Cantril ladder, 0–10)", fontsize=12)
r2_level = r**2
ax.set_title(
    f"Life satisfaction vs log GDP per capita, 2019 cross-section\n"
    f"OLS: β={slope:.2f}, R²={r2_level:.2f}  (residuals from this fit used in charts 3–5)",
    fontsize=13, fontweight="bold"
)
plt.tight_layout()
plt.savefig("output/02_sat_vs_log_gdp.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 02_sat_vs_log_gdp.png")

# ---------------------------------------------------------------------------
# Charts 3–5: Residuals vs growth over different windows
# ---------------------------------------------------------------------------

growth_specs = [
    ("growth_1yr",  "1yr",  "2018–2019",  "03_resid_vs_growth1yr.png"),
    ("growth_3yr",  "3yr",  "2016–2019",  "04_resid_vs_growth3yr.png"),
    ("growth_15yr", "15yr", "2004–2019",  "05_resid_vs_growth15yr.png"),
]

for col, label, period, fname in growth_specs:
    sub = df.dropna(subset=[col])
    fig, ax = plt.subplots(figsize=(11, 6))
    scatter_base(ax, sub[col], sub["resid"], sub["color"])
    slope, r2, p = add_ols_line(ax, sub[col].values, sub["resid"].values)
    legend_patches(ax)
    ax.set_xlabel(f"Annualised GDP per capita growth, {period} (%)", fontsize=12)
    ax.set_ylabel("Life satisfaction residual\n(after partialling out log GDP level)", fontsize=12)
    ax.set_title(
        f"Life satisfaction residual vs {label} GDP growth, 2019 cross-section\n"
        f"OLS: β={slope:.2f}, R²={r2:.2f}, p={p:.3f}",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(f"output/{fname}", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fname}")

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

print("\n--- OLS summary for residual charts ---")
print(f"{'Window':<8} {'β':>8} {'R²':>8} {'p':>8} {'N':>6}")
for col, label, period, _ in growth_specs:
    sub = df.dropna(subset=[col])
    s, _, r, p, _ = stats.linregress(sub[col], sub["resid"])
    print(f"{label:<8} {s:>8.3f} {r**2:>8.3f} {p:>8.3f} {len(sub):>6}")
