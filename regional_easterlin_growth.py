"""
Regional US replication of the Easterlin growth analysis.
Four cross-sections (~1972, ~1987, ~2002, ~2017) with three non-overlapping
15-year income growth windows. Mirrors easterlin_preCOVID.py but uses:
  - 9 US Census divisions instead of countries
  - Weighted GSS happiness (3–9 scale) instead of Cantril ladder
  - Real per capita personal income instead of GDP

Charts:
  1. Level: happiness vs log PCPI, 2×2 grid of cross-sections
  2. Residuals vs prior 15yr growth, CS2/CS3/CS4 side by side
  3. Pooled residuals vs 15yr growth (N=27)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import openpyxl
from scipy import stats

OUT = "output"

REGION_COLORS = {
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

CS_COLORS = {
    "~1972": "#1a9641",
    "~1987": "#2c7bb6",
    "~2002": "#e08214",
    "~2017": "#d7191c",
}

# ---------------------------------------------------------------------------
# Build annual regional happiness panel from GSS
# ---------------------------------------------------------------------------

wb = openpyxl.load_workbook("data/regional/GSS.xlsx")
ws = wb.active
rows = list(ws.iter_rows(values_only=True))
hdf = pd.DataFrame(rows[1:], columns=rows[0])
hdf["year"]    = pd.to_numeric(hdf["year"],   errors="coerce")
hdf["wtssps"]  = pd.to_numeric(hdf["wtssps"], errors="coerce")
hdf["happy_score"] = hdf["happy"].map({"Very happy": 9, "Pretty happy": 6, "Not too happy": 3})
hdf = hdf[~hdf["REGION_7222"].astype(str).str.startswith(".")].dropna(
    subset=["happy_score", "wtssps", "year", "REGION_7222"])

def wmean(g):
    return np.average(g["happy_score"], weights=g["wtssps"])

annual_happy = (
    hdf.groupby(["year", "REGION_7222"])
    .apply(wmean, include_groups=False)
    .reset_index(name="happiness")
)
annual_happy.columns = ["year", "region", "happiness"]

pcpi = pd.read_csv("output/regional_real_pcpi.csv")

# ---------------------------------------------------------------------------
# Cross-section definitions
#
#   hap_years:    GSS years to average for happiness
#   income_year:  year for income level
#   growth_base:  starting year for 15yr growth window (None for first CS)
# ---------------------------------------------------------------------------

CS_SPECS = [
    {"label": "~1972", "hap_years": [1972, 1973, 1974], "income_year": 1972, "growth_base": None,  "growth_label": None},
    {"label": "~1987", "hap_years": [1986, 1987, 1988], "income_year": 1987, "growth_base": 1972,  "growth_label": "1972–1987"},
    {"label": "~2002", "hap_years": [2000, 2002, 2004], "income_year": 2002, "growth_base": 1987,  "growth_label": "1987–2002"},
    {"label": "~2017", "hap_years": [2016, 2018],       "income_year": 2017, "growth_base": 2002,  "growth_label": "2002–2017"},
]

def build_cs(spec):
    hap = (
        annual_happy[annual_happy["year"].isin(spec["hap_years"])]
        .groupby("region", as_index=False)["happiness"].mean()
    )
    inc = pcpi[pcpi["year"] == spec["income_year"]][["region", "real_pcpi"]].copy()
    df = hap.merge(inc, on="region")
    df["log_pcpi"] = np.log(df["real_pcpi"])

    if spec["growth_base"] is not None:
        inc_base = pcpi[pcpi["year"] == spec["growth_base"]][["region", "real_pcpi"]].rename(
            columns={"real_pcpi": "real_pcpi_base"})
        df = df.merge(inc_base, on="region")
        n_yrs = spec["income_year"] - spec["growth_base"]
        df["growth"] = ((df["real_pcpi"] / df["real_pcpi_base"]) ** (1 / n_yrs) - 1) * 100

    df["color"] = df["region"].map(REGION_COLORS)
    df["label"] = spec["label"]

    sl, ic, r, _, _ = stats.linregress(df["log_pcpi"], df["happiness"])
    df["resid"] = df["happiness"] - (ic + sl * df["log_pcpi"])
    df["level_slope"] = sl
    df["level_ic"]    = ic
    df["level_r2"]    = r ** 2
    return df

frames = [build_cs(s) for s in CS_SPECS]

for cs, spec in zip(frames, CS_SPECS):
    print(f"{spec['label']}: β={cs['level_slope'].iloc[0]:.3f}, R²={cs['level_r2'].iloc[0]:.3f}", end="")
    if spec["growth_base"]:
        sl, _, r, p, _ = stats.linregress(cs["growth"], cs["resid"])
        print(f"  |  resid vs {spec['growth_label']}: β={sl:.3f}, R²={r**2:.3f}, p={p:.3f}", end="")
    print()

# ---------------------------------------------------------------------------
# Chart 1: 2×2 level scatter for all four cross-sections
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, (cs, spec) in zip(axes.flatten(), zip(frames, CS_SPECS)):
    sl  = cs["level_slope"].iloc[0]
    ic  = cs["level_ic"].iloc[0]
    r2  = cs["level_r2"].iloc[0]
    xr  = np.linspace(cs["log_pcpi"].min(), cs["log_pcpi"].max(), 200)

    for _, row in cs.iterrows():
        ax.scatter(row["log_pcpi"], row["happiness"],
                   color=row["color"], s=80, zorder=3,
                   edgecolors="white", linewidths=0.5)
        ax.annotate(row["region"], (row["log_pcpi"], row["happiness"]),
                    fontsize=6.5, textcoords="offset points", xytext=(5, 3), alpha=0.85)
    ax.plot(xr, ic + sl * xr, color="black", lw=1.6, ls="--", zorder=2)
    ax.grid(axis="both", ls="--", alpha=0.35)
    ax.set_xlabel("Log real per capita personal income (2017 $)", fontsize=11)
    ax.set_ylabel("Mean happiness (3–9 scale)", fontsize=11)
    ax.set_title(f"{spec['label']}  |  β={sl:.3f}, R²={r2:.2f}",
                 fontsize=12, fontweight="bold")

fig.suptitle("Happiness vs log real PCPI: US Census divisions, four cross-sections",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/reg_growth_01_levels.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: reg_growth_01_levels.png")

# ---------------------------------------------------------------------------
# Chart 2: residuals vs 15yr growth — three panels side by side (CS2/3/4)
# ---------------------------------------------------------------------------

growth_frames = [(cs, spec) for cs, spec in zip(frames, CS_SPECS) if spec["growth_base"]]

fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
for ax, (cs, spec) in zip(axes, growth_frames):
    sl, ic, r, p, _ = stats.linregress(cs["growth"], cs["resid"])
    xr = np.linspace(cs["growth"].min(), cs["growth"].max(), 200)

    for _, row in cs.iterrows():
        ax.scatter(row["growth"], row["resid"],
                   color=row["color"], s=80, zorder=3,
                   edgecolors="white", linewidths=0.5)
        ax.annotate(row["region"], (row["growth"], row["resid"]),
                    fontsize=6.5, textcoords="offset points", xytext=(4, 2), alpha=0.85)
    ax.plot(xr, ic + sl * xr, color="black", lw=1.6, ls="--", zorder=2)
    ax.axhline(0, color="grey", lw=0.8, alpha=0.4)
    ax.grid(axis="both", ls="--", alpha=0.35)
    ax.set_xlabel(f"Annualised real PCPI growth\n{spec['growth_label']} (%)", fontsize=11)
    ax.set_title(f"{spec['label']}  |  β={sl:.3f}, R²={r**2:.2f}, p={p:.3f}",
                 fontsize=12, fontweight="bold")

axes[0].set_ylabel("Happiness residual\n(after partialling out log PCPI level)", fontsize=11)
fig.suptitle("Happiness residual vs prior 15yr income growth: US Census divisions",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/reg_growth_02_resid_15yr.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: reg_growth_02_resid_15yr.png")

# ---------------------------------------------------------------------------
# Chart 3: pooled residuals vs 15yr growth (N=27)
# ---------------------------------------------------------------------------

pooled = pd.concat([cs for cs, spec in growth_frames], ignore_index=True)
sl, ic, r, p, se = stats.linregress(pooled["growth"], pooled["resid"])
xr = np.linspace(pooled["growth"].min(), pooled["growth"].max(), 200)
print(f"Pooled: β={sl:.3f}, SE={se:.3f}, R²={r**2:.3f}, p={p:.4f}, N={len(pooled)}")

fig, ax = plt.subplots(figsize=(11, 6))
for yr_label, grp in pooled.groupby("label"):
    for _, row in grp.iterrows():
        ax.scatter(row["growth"], row["resid"],
                   color=CS_COLORS[yr_label], s=65, zorder=3,
                   edgecolors="white", linewidths=0.5)
        ax.annotate(row["region"], (row["growth"], row["resid"]),
                    fontsize=6.5, textcoords="offset points", xytext=(4, 2),
                    color=CS_COLORS[yr_label], alpha=0.85)
ax.plot(xr, ic + sl * xr, color="black", lw=1.8, ls="--", zorder=2, label="Pooled OLS")
ax.axhline(0, color="grey", lw=0.8, alpha=0.4)
ax.grid(axis="both", ls="--", alpha=0.35)
ax.set_xlabel("Annualised real PCPI growth, prior 15 years (%)", fontsize=12)
ax.set_ylabel("Happiness residual\n(after partialling out log PCPI level)", fontsize=12)
ax.set_title(
    f"Pooled residuals vs 15yr income growth (~1987 + ~2002 + ~2017 cross-sections)\n"
    f"Pooled OLS: β={sl:.3f} (SE={se:.3f}), R²={r**2:.2f}, p={p:.3f}, N={len(pooled)}",
    fontsize=13, fontweight="bold")
patches = [mpatches.Patch(color=CS_COLORS[y], label=y)
           for y in ["~1987", "~2002", "~2017"]]
patches.append(plt.Line2D([0], [0], color="black", lw=1.8, ls="--", label="Pooled OLS"))
ax.legend(handles=patches, fontsize=9.5, framealpha=0.9)
plt.tight_layout()
plt.savefig(f"{OUT}/reg_growth_03_pooled.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: reg_growth_03_pooled.png")
