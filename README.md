# Bitcoin Trader Performance vs Market Sentiment Analysis

> **Objective:** Explore the relationship between trader performance on Hyperliquid and Bitcoin market sentiment (Fear & Greed Index), uncover hidden patterns, and deliver actionable insights for smarter trading strategies.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Datasets](#datasets)
3. [Methodology](#methodology)
4. [Key Findings](#key-findings)
5. [Statistical Analysis](#statistical-analysis)
6. [Visualizations](#visualizations)
7. [How to Run](#how-to-run)
8. [Requirements](#requirements)

---

## Project Overview

This project merges **historical trader data from Hyperliquid** (a decentralized perpetual-futures exchange) with the **Bitcoin Fear & Greed Index** to investigate whether market sentiment regimes influence trader profitability, win rates, directional bias, and risk behavior.

The analysis covers **211,218 trades** from **32 unique traders** over the period **May 2023 - May 2025**.

---

## Datasets

> **Download:** The raw datasets used in this project are available on Google Drive:
> [**Dataset Folder (Google Drive)**](https://drive.google.com/drive/u/0/folders/1B_mDzUGHIbFc4iKDOk4Cx2btLDbvFH7i)
>
> The folder contains both CSV files (`historical_data.csv` and `fear_greed_index.csv`). Download them and place them in the project root directory before running the analysis script. These files are excluded from the repository via `.gitignore` due to their large size (~47 MB combined).

### 1. Bitcoin Fear & Greed Index (`fear_greed_index.csv`)

| Column | Description |
|--------|-------------|
| `timestamp` | UNIX epoch timestamp |
| `value` | Numeric index (0-100) |
| `classification` | Sentiment label: Extreme Fear, Fear, Neutral, Greed, Extreme Greed |
| `date` | Calendar date (YYYY-MM-DD) |

- **Rows:** 2,644
- **Date range:** 2018-02-01 to 2025-05-02

### 2. Hyperliquid Historical Trader Data (`historical_data.csv`)

| Column | Description |
|--------|-------------|
| `Account` | Wallet address (anonymised trader ID) |
| `Coin` | Traded asset / symbol |
| `Execution Price` | Fill price of the trade |
| `Size Tokens` | Position size in token units |
| `Size USD` | Position size in USD |
| `Side` | BUY or SELL |
| `Timestamp IST` | Human-readable timestamp (DD-MM-YYYY HH:MM, IST) |
| `Start Position` | Position size before the trade |
| `Direction` | Buy / Sell / Close Long / Close Short |
| `Closed PnL` | Realized profit & loss in USD |
| `Fee` | Trading fee paid |

- **Rows:** 211,224
- **Date range:** Dec 2024 - Apr 2025

---

## Methodology

### Step 1 - Data Loading & Inspection
Both CSV files are loaded and their schemas inspected for column names, data types, and sample values.

### Step 2 - Cleaning & Standardisation
- **Trader timestamps** are parsed with `dayfirst=True` (DD-MM-YYYY IST format) and converted to UTC-aware datetime objects.
- A `date` column (date-only) is extracted from each dataset for merging.
- Column names are normalized to lowercase with underscores.
- PnL values are cast to numeric; rows with missing PnL are dropped.
- A binary `is_win` flag is derived (`Closed PnL > 0`).

### Step 3 - Merging on Date
A **left join** merges trader data with the daily sentiment classification on the `date` key. Rows without a matching sentiment label are dropped.

- **Result:** 211,218 merged rows (99.99% match rate).

### Step 4 - Analysis
Six analysis blocks are computed:

| Analysis | Description |
|----------|-------------|
| **PnL by Sentiment** | Average, median, total PnL, trade count, and standard deviation grouped by sentiment regime |
| **Win Rate by Sentiment** | Proportion of winning trades per regime |
| **Long/Short Bias** | Percentage of BUY vs SELL trades per regime |
| **Top/Bottom Traders** | Best and worst traders by total PnL (min 10 trades) |
| **Sentiment Transitions** | Average daily PnL during sentiment shifts (e.g., Fear -> Greed) |
| **Welch t-test** | Statistical test comparing Fear vs Greed PnL distributions |

### Step 5 - Visualization
- **Static dashboard** (`trader_sentiment_dashboard.png`): 9-panel matplotlib grid with bar charts, box plots, heatmaps, cumulative PnL lines, and a statistical summary.
- **Interactive dashboard** (`trader_sentiment_dashboard.html`): 6-panel Plotly dashboard with hover tooltips, violin plots, and zoom/pan controls.

### Step 6 - Key Insights
Automated extraction of the best/worst sentiment regimes, highest win-rate regime, statistical significance, and top sentiment transitions.

---

## Key Findings

### 1. Best Trading Regime: **Extreme Greed**
- **Avg PnL per trade: $67.89** (highest across all regimes)
- **Win rate: 46.5%** (also the highest)
- Traders perform best when the market is in euphoria.

### 2. Worst Trading Regime: **Neutral**
- **Avg PnL per trade: $34.31** (lowest)
- **Win rate: 39.7%**
- Neutral sentiment creates choppy, range-bound conditions that reduce edge.

### 3. PnL Ranking by Sentiment Regime

| Regime | Avg PnL | Win Rate | # Trades |
|--------|---------|----------|----------|
| Extreme Greed | $67.89 | 46.5% | 39,992 |
| Fear | $54.29 | 42.1% | 61,837 |
| Greed | $42.74 | 38.5% | 50,303 |
| Extreme Fear | $34.54 | 37.1% | 21,400 |
| Neutral | $34.31 | 39.7% | 37,686 |

### 4. Directional Bias
- During **Extreme Fear**, traders lean **slightly long** (51.1% buys) - contrarian behavior.
- During **Extreme Greed**, traders flip **net short** (44.9% buys) - profit-taking / hedging.
- All other regimes are near 50/50.

### 5. Sentiment Transitions
The most profitable transition is **Fear -> Greed** ($208,438 avg daily PnL), suggesting that traders capturing the sentiment reversal earn outsized returns. Conversely, **Neutral -> Greed** transitions are the only ones with negative average PnL (-$10,667/day).

### 6. Top Trader Concentration
The top trader (`0xb123...`) earned **$2.14M** total PnL across 14,733 trades with a 34% win rate, demonstrating that high profitability can coexist with low win rates when position sizing and risk management are strong.

---

## Statistical Analysis

### Welch t-test: Fear vs Greed PnL

| Metric | Value |
|--------|-------|
| t-statistic | -0.988 |
| p-value | 0.3234 |
| Conclusion | **NOT statistically significant** at 5% level |

While Extreme Greed shows the highest average PnL, the broader Fear vs Greed comparison is **not statistically significant** (p = 0.32). This means the observed difference could be due to sampling variability. The high variance in individual trade PnL (std > $500 across all regimes) dilutes the signal.

### Practical Implications
Despite the lack of statistical significance in the aggregate Fear vs Greed test, the **regime-level breakdown** reveals actionable patterns:
- Extreme Greed consistently outperforms on both PnL and win rate.
- Neutral is the weakest regime - traders may benefit from reducing position sizes or sitting out during neutral sentiment.
- Sentiment transition points (especially Fear -> Greed) are high-alpha opportunities.

---

## Visualizations

### Static Dashboard
The 9-panel matplotlib dashboard includes:
1. Average PnL per trade by sentiment
2. Win rate by sentiment
3. Trade volume by sentiment
4. PnL distribution (box plots, clipped +/- $500)
5. Leverage heatmap (N/A for this dataset)
6. Cumulative daily PnL by sentiment
7. Sentiment transition heatmap
8. Long trade % by sentiment
9. Statistical summary panel

### Interactive Dashboard
Open `trader_sentiment_dashboard.html` in any browser for interactive charts with:
- Hover tooltips showing exact values
- Zoom and pan on all axes
- Violin plots for PnL distributions
- Cumulative PnL time series

---

## How to Run

```bash
# 1. Install dependencies
pip install pandas numpy matplotlib seaborn scipy plotly

# 2. Ensure data files are in the same directory
#    - historical_data.csv
#    - fear_greed_index.csv

# 3. Run the analysis
python sentiment_analysis.py
```

### Output Files
| File | Description |
|------|-------------|
| `trader_sentiment_dashboard.png` | Static 9-panel matplotlib dashboard |
| `trader_sentiment_dashboard.html` | Interactive Plotly dashboard (open in browser) |

---

## Requirements

- Python 3.10+
- pandas
- numpy
- matplotlib
- seaborn
- scipy
- plotly

---

## Project Structure

```
trader performance/
├── sentiment_analysis.py          # Main analysis script
├── historical_data.csv            # Hyperliquid trader data
├── fear_greed_index.csv           # Bitcoin Fear & Greed Index
├── trader_sentiment_dashboard.png # Static dashboard output
├── trader_sentiment_dashboard.html# Interactive dashboard output
├── README.md                      # This file
├── requirements.txt               # Python dependencies
└── pyproject.toml                 # Project metadata
```
