# Does Growth Itself Raise Happiness?

Code for the blog post [Does Growth Itself Raise Happiness?](https://mattsclancy.github.io/2026/04/26/economic-growth-and-happiness.html) at mattsclancy.github.io.

The analysis asks whether the *pace* of GDP growth predicts life satisfaction above and beyond the income level it reaches, using international cross-sections and US regional data as a robustness check.

## Scripts

| Script | What it does |
|---|---|
| `easterlin_growth.py` | 2019 cross-section: residuals vs 1yr, 3yr, and 15yr GDP growth (charts 01–05) |
| `easterlin_twoyear.py` | 2011 and 2024 cross-sections: level scatter + residuals vs 13yr growth (charts 06–07) |
| `easterlin_preCOVID.py` | 2011 and 2019 cross-sections: level scatter, residuals vs 8yr growth, pooled (charts 08–10) |
| `regional_build_pcpi.py` | Builds real per capita personal income series for 9 US Census divisions from BEA SAINC1 + FRED deflator |
| `regional_easterlin_growth.py` | Regional US replication: three 15yr cross-sections, pooled growth residuals (charts reg_growth_01–03) |

Run scripts in this order for the regional analysis: `regional_build_pcpi.py` first, then `regional_easterlin_growth.py`. The international scripts are independent of each other.

## Data

### International (included in repo)

| File | Source |
|---|---|
| `data/gdp-per-capita-worldbank/gdp-per-capita-worldbank.csv` | [World Bank GDP per capita via Our World in Data](https://ourworldindata.org/grapher/gdp-per-capita-worldbank) |
| `data/happiness-cantril-ladder/happiness-cantril-ladder.csv` | [World Happiness Report via Our World in Data](https://ourworldindata.org/grapher/happiness-cantril-ladder) |

### Regional US (not included — download separately)

Place these files in `data/regional/` before running the regional scripts:

| File | Source |
|---|---|
| `Table.csv` | BEA Regional Data: [SAINC1 — state personal income and population](https://apps.bea.gov/itable/iTable.cfm?ReqID=70&step=1), download all states, all years |
| `GDPDEF.csv` | FRED: [GDP deflator (GDPDEF)](https://fred.stlouisfed.org/series/GDPDEF), download as CSV with column `GDPDEF` |
| `GSS.xlsx` | [GSS Data Explorer](https://gssdataexplorer.norc.org/) — variables: `year`, `happy`, `wtssps`, `REGION_7222` |

## Dependencies

```
pip install pandas numpy matplotlib scipy statsmodels openpyxl
```

Python 3.9+.

## Output

All charts are saved to `output/`. The three charts used in the blog post are:
- `output/05_resid_vs_growth15yr.png` — 2019 residuals vs 15yr growth
- `output/09_resid_growth8yr_precovid.png` — side-by-side 2011 and 2019
- `output/10_resid_growth8yr_pooled.png` — pooled pre-COVID estimate
- `output/reg_growth_03_pooled.png` — US regional pooled estimate
