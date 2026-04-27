"""
Two pre-COVID cross-sections (2011 and 2019): log GDP vs life satisfaction
trendlines, residuals vs prior 8-year GDP growth, and a pooled estimate.

Growth windows (non-overlapping):
  2011 cross-section: 2003–2011
  2019 cross-section: 2011–2019
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

gdp = pd.read_csv("data/gdp-per-capita-worldbank/gdp-per-capita-worldbank.csv")
gdp = gdp.rename(columns={"GDP per capita": "gdp", "World region according to OWID": "region"})
whr = pd.read_csv("data/happiness-cantril-ladder/happiness-cantril-ladder.csv")
whr = whr.rename(columns={"Self-reported life satisfaction": "life_sat"})

gdp_wide = gdp.pivot_table(
    index=["Code", "Entity", "region"], columns="Year", values="gdp"
).reset_index()

REGION_COLORS = {
    "Africa":        "#e08214",
    "Asia":          "#2c7bb6",
    "Europe":        "#1a9641",
    "North America": "#d7191c",
    "South America": "#7b3294",
    "Oceania":       "#636363",
}
YEAR_COLORS = {"2011": "#2c7bb6", "2019": "#e08214"}

def rcolor(r):
    for key, c in REGION_COLORS.items():
        if isinstance(r, str) and key in r:
            return c
    return "#aaaaaa"

region_patches = [mpatches.Patch(color=c, label=r) for r, c in REGION_COLORS.items()]
year_patches   = [mpatches.Patch(color=c, label=y) for y, c in YEAR_COLORS.items()]

# ---------------------------------------------------------------------------
# Build cross-sections
# ---------------------------------------------------------------------------

specs = [
    {"cross": 2011, "base": 2003, "growth_label": "2003–2011"},
    {"cross": 2019, "base": 2011, "growth_label": "2011–2019"},
]

frames = []
for s in specs:
    cy, by = s["cross"], s["base"]
    whr_yr = whr[whr["Year"] == cy][["Code", "life_sat"]]
    df = whr_yr.merge(gdp_wide[["Code", "Entity", "region", cy, by]], on="Code", how="inner")
    df = df.dropna(subset=["life_sat", cy, by])
    df = df[(df[cy] > 0) & (df[by] > 0)].copy()
    df["log_gdp"]      = np.log(df[cy])
    df["growth_8yr"]   = ((df[cy] / df[by]) ** (1 / 8) - 1) * 100
    df["cross_year"]   = str(cy)
    df["growth_label"] = s["growth_label"]
    df["color_region"] = df["region"].apply(rcolor)
    df["color_year"]   = YEAR_COLORS[str(cy)]

    sl, ic, r, _, _ = stats.linregress(df["log_gdp"], df["life_sat"])
    df["resid"] = df["life_sat"] - (ic + sl * df["log_gdp"])
    df["level_slope"] = sl
    df["level_r2"]    = r ** 2

    frames.append(df)
    print(f"{cy}: N={len(df)}, log-GDP β={sl:.3f}, R²={r**2:.3f}")

# ---------------------------------------------------------------------------
# Chart 1: log GDP vs life satisfaction (side-by-side)
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for ax, df in zip(axes, frames):
    cy = df["cross_year"].iloc[0]
    sl, r2 = df["level_slope"].iloc[0], df["level_r2"].iloc[0]
    ax.scatter(df["log_gdp"], df["life_sat"],
               c=df["color_region"], s=22, alpha=0.75, linewidths=0.3, edgecolors="white")
    xr = np.linspace(df["log_gdp"].min(), df["log_gdp"].max(), 200)
    ic = df["life_sat"].mean() - sl * df["log_gdp"].mean()
    ax.plot(xr, ic + sl * xr, color="black", lw=1.6, ls="--")
    ax.set_xlabel("Log GDP per capita (2021 int'l $, PPP)", fontsize=12)
    ax.set_title(f"{cy}  |  β={sl:.3f}, R²={r2:.2f}", fontsize=13, fontweight="bold")
    ax.grid(axis="both", ls="--", alpha=0.35)
axes[0].set_ylabel("Life satisfaction (Cantril ladder, 0–10)", fontsize=12)
axes[1].legend(handles=region_patches, fontsize=8, framealpha=0.9, loc="upper left")
fig.suptitle("Life satisfaction vs log GDP per capita: 2011 and 2019 cross-sections",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("output/08_log_gdp_precovid.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 08_log_gdp_precovid.png")

# ---------------------------------------------------------------------------
# Chart 2: residuals vs 8yr growth (side-by-side)
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for ax, df in zip(axes, frames):
    cy = df["cross_year"].iloc[0]
    gl = df["growth_label"].iloc[0]
    ax.scatter(df["growth_8yr"], df["resid"],
               c=df["color_region"], s=22, alpha=0.75, linewidths=0.3, edgecolors="white")
    ax.axhline(0, color="grey", lw=0.8, alpha=0.4)
    sl, ic, r, p, _ = stats.linregress(df["growth_8yr"], df["resid"])
    xr = np.linspace(df["growth_8yr"].min(), df["growth_8yr"].max(), 200)
    ax.plot(xr, ic + sl * xr, color="black", lw=1.6, ls="--")
    ax.set_xlabel(f"Annualised GDP per capita growth, {gl} (%)", fontsize=12)
    ax.set_title(f"{cy}  |  β={sl:.3f}, R²={r**2:.2f}, p={p:.3f}", fontsize=13, fontweight="bold")
    ax.grid(axis="both", ls="--", alpha=0.35)
    print(f"Resid vs 8yr growth ({cy}): β={sl:.3f}, R²={r**2:.3f}, p={p:.4f}, N={len(df)}")
axes[0].set_ylabel("Life satisfaction residual\n(after partialling out log GDP level)", fontsize=12)
axes[1].legend(handles=region_patches, fontsize=8, framealpha=0.9, loc="upper right")
fig.suptitle("Life satisfaction residual vs prior 8-year GDP growth: 2011 and 2019",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("output/09_resid_growth8yr_precovid.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 09_resid_growth8yr_precovid.png")

# ---------------------------------------------------------------------------
# Chart 3: pooled residuals vs 8yr growth
# ---------------------------------------------------------------------------

pooled = pd.concat(frames, ignore_index=True)
sl, ic, r, p, se = stats.linregress(pooled["growth_8yr"], pooled["resid"])
print(f"Pooled: β={sl:.3f}, R²={r**2:.3f}, p={p:.4f}, N={len(pooled)}")

fig, ax = plt.subplots(figsize=(11, 6))
for yr, grp in pooled.groupby("cross_year"):
    ax.scatter(grp["growth_8yr"], grp["resid"],
               c=YEAR_COLORS[yr], s=22, alpha=0.75, linewidths=0.3,
               edgecolors="white", label=yr)
ax.axhline(0, color="grey", lw=0.8, alpha=0.4)
xr = np.linspace(pooled["growth_8yr"].min(), pooled["growth_8yr"].max(), 200)
ax.plot(xr, ic + sl * xr, color="black", lw=1.8, ls="--", label="Pooled OLS")
ax.set_xlabel("Annualised GDP per capita growth, prior 8 years (%)", fontsize=12)
ax.set_ylabel("Life satisfaction residual\n(after partialling out log GDP level)", fontsize=12)
ax.set_title(
    f"Pooled residuals vs 8-year GDP growth (2011 + 2019 cross-sections)\n"
    f"Pooled OLS: β={sl:.3f}, R²={r**2:.2f}, p={p:.3f}, N={len(pooled)}",
    fontsize=13, fontweight="bold"
)
ax.legend(fontsize=9.5, framealpha=0.9)
ax.grid(axis="both", ls="--", alpha=0.35)
plt.tight_layout()
plt.savefig("output/10_resid_growth8yr_pooled.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 10_resid_growth8yr_pooled.png")
