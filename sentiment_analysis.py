"""
=============================================================
  Bitcoin Trader Performance vs Market Sentiment Analysis
  Hyperliquid Historical Data  ×  Fear & Greed Index
=============================================================
USAGE:
    pip install pandas numpy matplotlib seaborn scipy plotly
    python sentiment_analysis.py

EXPECTED FILES (same directory):
    historical_data.csv   – Hyperliquid trader data
    fear_greed.csv        – Bitcoin Fear/Greed Index
=============================================================
"""

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# Force UTF-8 output on Windows (avoids cp1252 encoding errors)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# ── optional: richer interactive charts ──────────────────
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY = True
except ImportError:
    PLOTLY = False
    print("plotly not installed – static matplotlib charts only")

# ─────────────────────────────────────────────────────────
# 0.  CONFIG
# ─────────────────────────────────────────────────────────
TRADER_FILE  = "historical_data.csv"
SENTIMENT_FILE = "fear_greed_index.csv"
OUTPUT_HTML  = "trader_sentiment_dashboard.html"

SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
SENTIMENT_COLORS = {
    "Extreme Fear": "#c0392b",
    "Fear":         "#e67e22",
    "Neutral":      "#7f8c8d",
    "Greed":        "#27ae60",
    "Extreme Greed":"#1abc9c",
}

# ─────────────────────────────────────────────────────────
# 1.  LOAD & INSPECT
# ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 1 – Loading data")
print("="*60)

# ── Trader data ───────────────────────────────────────────
df_trader = pd.read_csv(TRADER_FILE)
print(f"\nTrader data shape : {df_trader.shape}")
print(df_trader.dtypes)
print(df_trader.head(3))

# ── Sentiment data ────────────────────────────────────────
df_fg = pd.read_csv(SENTIMENT_FILE)
print(f"\nFear/Greed shape  : {df_fg.shape}")
print(df_fg.dtypes)
print(df_fg.head(3))

# ─────────────────────────────────────────────────────────
# 2.  CLEAN & STANDARDISE
# ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 2 – Cleaning")
print("="*60)

# ── Auto-detect date/time columns ─────────────────────────
def find_date_col(df, candidates):
    # 1. Exact (case-insensitive) match
    col_lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in col_lower_map:
            return col_lower_map[cand.lower()]
    # 2. Substring match (case-insensitive), prefer shorter column names
    for cand in candidates:
        matches = [c for c in df.columns if cand.lower() in c.lower()]
        if matches:
            return min(matches, key=len)  # shortest match is usually best
    # 3. Fallback: first column that parses as datetime
    for c in df.columns:
        try:
            pd.to_datetime(df[c].iloc[:5])
            return c
        except Exception:
            pass
    return None

# ── Trader data ───────────────────────────────────────────
time_col = find_date_col(df_trader, ["time", "timestamp ist", "timestamp", "date", "Date", "Time"])
if time_col is None:
    raise ValueError("Cannot find a datetime column in trader data. "
                     "Please set time_col manually.")

# Detect DD-MM-YYYY format (day-first) by checking if any day value > 12
_sample = df_trader[time_col].astype(str).head(50)
_dayfirst = _sample.str.match(r'^\d{2}-\d{2}-\d{4}').any()
df_trader[time_col] = pd.to_datetime(
    df_trader[time_col], utc=True, dayfirst=_dayfirst, errors="coerce"
)
df_trader["date"] = df_trader[time_col].dt.date
df_trader.dropna(subset=[time_col], inplace=True)

# Normalise column names
df_trader.columns = df_trader.columns.str.lower().str.strip().str.replace(" ", "_")

# Ensure numeric PnL
pnl_col = next((c for c in df_trader.columns if "pnl" in c or "pnl" in c.lower()), None)
if pnl_col is None:
    raise ValueError("No PnL column found in trader data.")
df_trader[pnl_col] = pd.to_numeric(df_trader[pnl_col], errors="coerce")
df_trader.dropna(subset=[pnl_col], inplace=True)
df_trader.rename(columns={pnl_col: "closed_pnl"}, inplace=True)

# Side column (long / short)
side_col = next((c for c in df_trader.columns if "side" in c), None)

# Leverage column
lev_col = next((c for c in df_trader.columns if "leverage" in c or "lev" in c.lower()), None)
if lev_col:
    df_trader[lev_col] = pd.to_numeric(df_trader[lev_col], errors="coerce")
    df_trader.rename(columns={lev_col: "leverage"}, inplace=True)
    lev_col = "leverage"

# Win flag
df_trader["is_win"] = (df_trader["closed_pnl"] > 0).astype(int)

print(f"  Trader rows after cleaning : {len(df_trader):,}")

# ── Fear/Greed ────────────────────────────────────────────
fg_date_col = find_date_col(df_fg, ["date", "Date", "timestamp", "time"])
if fg_date_col is None:
    raise ValueError("Cannot find a date column in Fear/Greed data.")

df_fg[fg_date_col] = pd.to_datetime(df_fg[fg_date_col], errors="coerce")
df_fg["date"] = df_fg[fg_date_col].dt.date
df_fg.dropna(subset=[fg_date_col], inplace=True)

# Classification column
class_col = next(
    (c for c in df_fg.columns
     if any(k in c.lower() for k in ["class", "label", "sentiment", "category"])),
    None
)
if class_col:
    df_fg.rename(columns={class_col: "sentiment"}, inplace=True)
else:
    # Try to derive from numeric value
    val_col = next((c for c in df_fg.columns if "value" in c.lower()), None)
    if val_col:
        df_fg[val_col] = pd.to_numeric(df_fg[val_col], errors="coerce")
        bins   = [0, 25, 45, 55, 75, 100]
        labels = ["Extreme Fear","Fear","Neutral","Greed","Extreme Greed"]
        df_fg["sentiment"] = pd.cut(df_fg[val_col], bins=bins, labels=labels)
    else:
        raise ValueError("Cannot find classification or numeric value in Fear/Greed data.")

df_fg["sentiment"] = df_fg["sentiment"].astype(str).str.strip()
print(f"  Sentiment distribution:\n{df_fg['sentiment'].value_counts()}")

# ─────────────────────────────────────────────────────────
# 3.  MERGE
# ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 3 – Merging on date")
print("="*60)

df = df_trader.merge(
    df_fg[["date", "sentiment"]],
    on="date",
    how="left"
)
df.dropna(subset=["sentiment"], inplace=True)
print(f"  Merged rows: {len(df):,}")
print(f"  Date range : {df['date'].min()} -> {df['date'].max()}")

# Binary Fear / Greed flag
df["fear_or_greed"] = df["sentiment"].apply(
    lambda s: "Fear" if "fear" in str(s).lower() else
              ("Greed" if "greed" in str(s).lower() else "Neutral")
)

# ─────────────────────────────────────────────────────────
# 4.  ANALYSIS
# ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 4 – Analysis")
print("="*60)

# ── 4a. PnL by sentiment regime ───────────────────────────
pnl_by_sentiment = (
    df.groupby("sentiment")["closed_pnl"]
    .agg(["mean", "median", "sum", "count", "std"])
    .rename(columns={"mean":"avg_pnl","median":"median_pnl","sum":"total_pnl",
                     "count":"n_trades","std":"std_pnl"})
    .reindex([s for s in SENTIMENT_ORDER if s in df["sentiment"].unique()])
)
print("\n── PnL by sentiment ──")
print(pnl_by_sentiment.round(2).to_string())

# ── 4b. Win rate by sentiment ─────────────────────────────
win_by_sentiment = (
    df.groupby("sentiment")["is_win"]
    .agg(["mean", "count"])
    .rename(columns={"mean":"win_rate","count":"n_trades"})
    .reindex([s for s in SENTIMENT_ORDER if s in df["sentiment"].unique()])
)
win_by_sentiment["win_rate_pct"] = win_by_sentiment["win_rate"] * 100
print("\n── Win rate by sentiment ──")
print(win_by_sentiment.round(2).to_string())

# ── 4c. Leverage by sentiment (if available) ──────────────
if lev_col:
    lev_by_sentiment = (
        df.groupby("sentiment")["leverage"]
        .agg(["mean","median","max"])
        .reindex([s for s in SENTIMENT_ORDER if s in df["sentiment"].unique()])
    )
    print("\n── Leverage by sentiment ──")
    print(lev_by_sentiment.round(2).to_string())

# ── 4d. Long/Short bias by sentiment ─────────────────────
if side_col:
    side_col_clean = "side"
    df_side = df.copy()
    df_side[side_col_clean] = df_side[side_col_clean].str.lower().str.strip()
    side_bias = (
        df_side.groupby(["sentiment", side_col_clean])
        .size()
        .unstack(fill_value=0)
    )
    if "buy" in side_bias.columns and "sell" in side_bias.columns:
        side_bias["long_pct"] = (
            side_bias["buy"] / (side_bias["buy"] + side_bias["sell"]) * 100
        )
    print("\n── Long/Short bias by sentiment ──")
    print(side_bias.round(1).to_string())

# ── 4e. Top vs bottom trader performance ──────────────────
acct_col = next((c for c in df.columns if "account" in c.lower()), None)
if acct_col:
    trader_stats = (
        df.groupby(acct_col)
        .agg(
            total_pnl=("closed_pnl", "sum"),
            avg_pnl=("closed_pnl", "mean"),
            win_rate=("is_win", "mean"),
            n_trades=("closed_pnl", "count"),
        )
        .query("n_trades >= 10")
        .sort_values("total_pnl", ascending=False)
    )
    top10    = trader_stats.head(10)
    bottom10 = trader_stats.tail(10)
    print("\n── Top 10 traders ──")
    print(top10.round(2).to_string())
    print("\n── Bottom 10 traders ──")
    print(bottom10.round(2).to_string())

# ── 4f. Sentiment transitions (Fear→Greed alpha) ──────────
daily = (
    df.groupby(["date", "sentiment"])
    .agg(daily_pnl=("closed_pnl", "sum"), n_trades=("closed_pnl", "count"))
    .reset_index()
    .sort_values("date")
)
daily["prev_sentiment"] = daily["sentiment"].shift(1)
daily["transition"] = daily["prev_sentiment"] + " -> " + daily["sentiment"]

transition_pnl = (
    daily.groupby("transition")["daily_pnl"]
    .agg(["mean","count"])
    .rename(columns={"mean":"avg_daily_pnl","count":"days"})
    .sort_values("avg_daily_pnl", ascending=False)
)
print("\n── Sentiment transitions (avg daily PnL) ──")
print(transition_pnl.round(2).to_string())

# ── 4g. Statistical test: Fear vs Greed PnL ───────────────
fear_pnl  = df[df["fear_or_greed"] == "Fear"]["closed_pnl"].dropna()
greed_pnl = df[df["fear_or_greed"] == "Greed"]["closed_pnl"].dropna()
t_stat, p_val = stats.ttest_ind(fear_pnl, greed_pnl, equal_var=False)
print(f"\n── Welch t-test: Fear vs Greed PnL ──")
print(f"  t = {t_stat:.3f}  |  p = {p_val:.4f}")
print(f"  {'SIGNIFICANT' if p_val < 0.05 else 'NOT significant'} at 5% level")

# ─────────────────────────────────────────────────────────
# 5.  VISUALISATION
# ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 5 – Plotting")
print("="*60)

# ── Static matplotlib dashboard ───────────────────────────
fig = plt.figure(figsize=(20, 18))
fig.suptitle("Hyperliquid Trader Performance × Bitcoin Fear/Greed Index",
             fontsize=16, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# sentiment order present in data
present = [s for s in SENTIMENT_ORDER if s in df["sentiment"].unique()]
colors  = [SENTIMENT_COLORS[s] for s in present]

# ── [0,0] Avg PnL by sentiment ───────────────────────────
ax0 = fig.add_subplot(gs[0, 0])
vals = pnl_by_sentiment.loc[present, "avg_pnl"]
bars = ax0.bar(present, vals, color=colors, edgecolor="white", linewidth=0.5)
ax0.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax0.set_title("Avg PnL per trade by sentiment")
ax0.set_ylabel("USD")
ax0.set_xticklabels(present, rotation=30, ha="right", fontsize=8)
for b, v in zip(bars, vals):
    ax0.text(b.get_x() + b.get_width()/2, b.get_height() + abs(vals.max())*0.02,
             f"${v:,.0f}", ha="center", va="bottom", fontsize=7)

# ── [0,1] Win rate by sentiment ──────────────────────────
ax1 = fig.add_subplot(gs[0, 1])
wr = win_by_sentiment.loc[present, "win_rate_pct"]
ax1.bar(present, wr, color=colors, edgecolor="white", linewidth=0.5)
ax1.axhline(50, color="gray", linewidth=0.8, linestyle="--", label="50 % break-even")
ax1.set_title("Win rate by sentiment")
ax1.set_ylabel("Win rate (%)")
ax1.set_xticklabels(present, rotation=30, ha="right", fontsize=8)
ax1.set_ylim(0, 100)
ax1.legend(fontsize=8)

# ── [0,2] Trade count by sentiment ───────────────────────
ax2 = fig.add_subplot(gs[0, 2])
n = pnl_by_sentiment.loc[present, "n_trades"]
ax2.bar(present, n, color=colors, edgecolor="white", linewidth=0.5)
ax2.set_title("Number of trades by sentiment")
ax2.set_ylabel("Trades")
ax2.set_xticklabels(present, rotation=30, ha="right", fontsize=8)

# ── [1,0] PnL distribution box plot ──────────────────────
ax3 = fig.add_subplot(gs[1, 0])
bplot_data = [df[df["sentiment"] == s]["closed_pnl"].clip(-500, 500).values
              for s in present]
bp = ax3.boxplot(bplot_data, patch_artist=True, notch=False,
                 medianprops=dict(color="white", linewidth=2))
for patch, c in zip(bp["boxes"], colors):
    patch.set_facecolor(c)
ax3.set_xticklabels(present, rotation=30, ha="right", fontsize=8)
ax3.set_title("PnL distribution (clipped ±500)")
ax3.set_ylabel("USD")
ax3.axhline(0, color="black", linewidth=0.8, linestyle="--")

# ── [1,1] Leverage heat-map (if available) ───────────────
ax4 = fig.add_subplot(gs[1, 1])
if lev_col:
    lev_data = lev_by_sentiment.loc[present].rename(
        columns={"mean":"Mean","median":"Median","max":"Max"})
    sns.heatmap(lev_data.T, ax=ax4, cmap="YlOrRd", annot=True, fmt=".1f",
                cbar_kws={"shrink":0.8}, linewidths=0.5)
    ax4.set_title("Leverage by sentiment")
    ax4.set_xticklabels(present, rotation=30, ha="right", fontsize=8)
else:
    ax4.text(0.5, 0.5, "No leverage data\navailable",
             ha="center", va="center", transform=ax4.transAxes, fontsize=12)
    ax4.set_title("Leverage heatmap")
    ax4.axis("off")

# ── [1,2] Daily PnL cumulative by sentiment ──────────────
ax5 = fig.add_subplot(gs[1, 2])
for s in present:
    s_daily = daily[daily["sentiment"] == s]["daily_pnl"].cumsum()
    ax5.plot(range(len(s_daily)), s_daily.values,
             label=s, color=SENTIMENT_COLORS[s], linewidth=1.5)
ax5.set_title("Cumulative daily PnL by sentiment")
ax5.set_ylabel("Cumulative USD")
ax5.set_xlabel("Day index")
ax5.legend(fontsize=7, ncol=2)
ax5.axhline(0, color="black", linewidth=0.5, linestyle="--")

# ── [2,0] Sentiment transition heatmap ───────────────────
ax6 = fig.add_subplot(gs[2, 0])
try:
    trans_pivot = transition_pnl.reset_index()
    trans_pivot[["from_s", "to_s"]] = trans_pivot["transition"].str.split(" -> ", expand=True)
    heat = trans_pivot.pivot(index="from_s", columns="to_s", values="avg_daily_pnl")
    sns.heatmap(heat, ax=ax6, cmap="RdYlGn", annot=True, fmt=".0f",
                center=0, linewidths=0.5, cbar_kws={"shrink":0.8})
    ax6.set_title("Avg daily PnL: sentiment transitions")
    ax6.set_xlabel("To sentiment")
    ax6.set_ylabel("From sentiment")
    ax6.tick_params(axis="x", rotation=30, labelsize=7)
    ax6.tick_params(axis="y", rotation=0, labelsize=7)
except Exception:
    ax6.text(0.5, 0.5, "Not enough\ntransition data",
             ha="center", va="center", transform=ax6.transAxes)
    ax6.set_title("Transition heatmap")
    ax6.axis("off")

# ── [2,1] Long / Short bias by sentiment ─────────────────
ax7 = fig.add_subplot(gs[2, 1])
if side_col and "long_pct" in side_bias.columns:
    lp = side_bias.loc[
        [s for s in present if s in side_bias.index], "long_pct"
    ]
    bars7 = ax7.bar(lp.index, lp.values, color=colors[:len(lp)],
                    edgecolor="white", linewidth=0.5)
    ax7.axhline(50, color="gray", linewidth=0.8, linestyle="--", label="50 % neutral")
    ax7.set_title("Long trade % by sentiment")
    ax7.set_ylabel("Long %")
    ax7.set_ylim(0, 100)
    ax7.set_xticklabels(lp.index, rotation=30, ha="right", fontsize=8)
    ax7.legend(fontsize=8)
else:
    ax7.text(0.5, 0.5, "No side data\navailable",
             ha="center", va="center", transform=ax7.transAxes, fontsize=12)
    ax7.set_title("Long/Short bias")
    ax7.axis("off")

# ── [2,2] Stat summary text ───────────────────────────────
ax8 = fig.add_subplot(gs[2, 2])
ax8.axis("off")
summary_lines = [
    "Statistical Summary",
    "─" * 30,
    f"Total trades analysed : {len(df):,}",
    f"Date range            : {df['date'].min()} – {df['date'].max()}",
    f"Unique traders        : {df[acct_col].nunique():,}" if acct_col else "",
    "",
    "Avg PnL per trade:",
]
for s in present:
    v = pnl_by_sentiment.loc[s, "avg_pnl"]
    summary_lines.append(f"  {s:<18}: ${v:>10.2f}")
summary_lines += [
    "",
    f"Welch t-test (Fear vs Greed PnL):",
    f"  t = {t_stat:.3f}   p = {p_val:.4f}",
    f"  {'★ Significant' if p_val < 0.05 else '  Not significant'} at 5%",
]
ax8.text(0.05, 0.95, "\n".join(l for l in summary_lines if l is not None),
         transform=ax8.transAxes, fontsize=9, va="top",
         fontfamily="monospace",
         bbox=dict(boxstyle="round,pad=0.5", facecolor="#f9f9f9", edgecolor="#ccc"))

plt.savefig("trader_sentiment_dashboard.png", dpi=150, bbox_inches="tight")
print("  Saved: trader_sentiment_dashboard.png")

# ─────────────────────────────────────────────────────────
# 6.  PLOTLY INTERACTIVE DASHBOARD (bonus)
# ─────────────────────────────────────────────────────────
if PLOTLY:
    print("\n  Building interactive Plotly dashboard…")

    fig_p = make_subplots(
        rows=2, cols=3,
        subplot_titles=[
            "Avg PnL by sentiment", "Win rate by sentiment", "Trade volume",
            "PnL violin plot", "Leverage by sentiment", "Cumulative PnL"
        ],
        vertical_spacing=0.18,
        horizontal_spacing=0.1,
    )

    # Row 1 col 1 – avg PnL
    fig_p.add_trace(go.Bar(
        x=present,
        y=pnl_by_sentiment.loc[present, "avg_pnl"].values,
        marker_color=[SENTIMENT_COLORS[s] for s in present],
        name="Avg PnL",
        showlegend=False,
    ), row=1, col=1)

    # Row 1 col 2 – win rate
    fig_p.add_trace(go.Bar(
        x=present,
        y=win_by_sentiment.loc[present, "win_rate_pct"].values,
        marker_color=[SENTIMENT_COLORS[s] for s in present],
        name="Win rate",
        showlegend=False,
    ), row=1, col=2)
    fig_p.add_hline(y=50, line_dash="dash", line_color="gray", row=1, col=2)

    # Row 1 col 3 – trade count
    fig_p.add_trace(go.Bar(
        x=present,
        y=pnl_by_sentiment.loc[present, "n_trades"].values,
        marker_color=[SENTIMENT_COLORS[s] for s in present],
        name="Trade count",
        showlegend=False,
    ), row=1, col=3)

    # Row 2 col 1 – violin
    for s in present:
        sample = df[df["sentiment"] == s]["closed_pnl"].clip(-500, 500)
        fig_p.add_trace(go.Violin(
            y=sample, name=s,
            line_color=SENTIMENT_COLORS[s],
            fillcolor=SENTIMENT_COLORS[s],
            opacity=0.6,
            showlegend=False,
        ), row=2, col=1)

    # Row 2 col 2 – leverage
    if lev_col:
        fig_p.add_trace(go.Bar(
            x=present,
            y=lev_by_sentiment.loc[present, "mean"].values,
            marker_color=[SENTIMENT_COLORS[s] for s in present],
            name="Avg leverage",
            showlegend=False,
        ), row=2, col=2)
    else:
        fig_p.add_annotation(text="No leverage data", row=2, col=2,
                              showarrow=False, font_size=14)

    # Row 2 col 3 – cumulative PnL
    for s in present:
        s_daily = daily[daily["sentiment"] == s]["daily_pnl"].cumsum()
        fig_p.add_trace(go.Scatter(
            y=s_daily.values,
            mode="lines",
            name=s,
            line=dict(color=SENTIMENT_COLORS[s], width=2),
        ), row=2, col=3)

    fig_p.update_layout(
        height=750,
        title_text="<b>Hyperliquid × Fear/Greed – Interactive Dashboard</b>",
        template="plotly_white",
        font=dict(family="Arial", size=12),
    )
    fig_p.write_html(OUTPUT_HTML)
    print(f"  Saved: {OUTPUT_HTML}  (open in browser)")

# ─────────────────────────────────────────────────────────
# 7.  KEY INSIGHTS (printed)
# ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 6 – Key Insights")
print("="*60)

if pnl_by_sentiment.empty or len(df) == 0:
    print("\n  [!] No merged data available - cannot produce insights.")
    print("     Check that the trader date range overlaps the Fear/Greed date range.")
else:
    best_regime  = pnl_by_sentiment["avg_pnl"].idxmax()
    worst_regime = pnl_by_sentiment["avg_pnl"].idxmin()
    highest_wr   = win_by_sentiment["win_rate_pct"].idxmax()

    insight_5 = ""
    if not transition_pnl.empty:
        insight_5 = (
            f"  5. Top sentiment transition (avg daily PnL):\n"
            f"       {transition_pnl.index[0]} -> "
            f"${transition_pnl.iloc[0]['avg_daily_pnl']:,.0f}/day"
        )

    print(f"""
  1. BEST trading regime     : {best_regime}
       Avg PnL = ${pnl_by_sentiment.loc[best_regime,'avg_pnl']:,.2f}

  2. WORST trading regime    : {worst_regime}
       Avg PnL = ${pnl_by_sentiment.loc[worst_regime,'avg_pnl']:,.2f}

  3. HIGHEST win-rate regime : {highest_wr}
       Win rate = {win_by_sentiment.loc[highest_wr,'win_rate_pct']:.1f}%

  4. Fear vs Greed PnL difference is
       {'STATISTICALLY SIGNIFICANT (p<0.05)' if p_val < 0.05
        else 'NOT statistically significant (p>0.05)'}

{insight_5}
""")

print("="*60)
print("  Done. Check your working directory for output files.")
print("="*60)
