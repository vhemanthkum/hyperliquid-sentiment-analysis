"""
=============================================================
  Hyperliquid x Bitcoin Fear & Greed -- Full Analysis Script
  Primetrade.ai Data Science Assignment
  Author : V Hemanth Kumar
  Date   : June 2026
=============================================================

Usage:
    python analysis.py

Dependencies:
    pip install -r requirements.txt

Outputs:
    - Prints key statistics and findings to console
    - Saves 8 charts to charts/ directory
"""

import os
import sys
import warnings

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
CHARTS_DIR = os.path.join(BASE_DIR, "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)

DARK_BG   = "#0a0c10"
DARK_CARD = "#111318"
COLORS = {
    "Extreme Fear": "#ef4444",
    "Fear":         "#f97316",
    "Neutral":      "#6b7280",
    "Greed":        "#22c55e",
    "Extreme Greed":"#10b981",
}
SENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

plt.rcParams.update({
    "figure.facecolor": DARK_BG,
    "axes.facecolor":   DARK_CARD,
    "axes.edgecolor":   "#232830",
    "axes.labelcolor":  "#8b92a5",
    "xtick.color":      "#555e72",
    "ytick.color":      "#555e72",
    "text.color":       "#e8eaf0",
    "grid.color":       "#232830",
    "grid.linewidth":   0.5,
    "font.family":      "DejaVu Sans",
    "font.size":        10,
})

DIV = "=" * 60


# -----------------------------------------------------------------------
# 1. LOAD DATA
# -----------------------------------------------------------------------
def load_data():
    print("Loading datasets ...")

    fg = pd.read_csv(os.path.join(DATA_DIR, "fear_greed_index.csv"))
    fg["date"] = pd.to_datetime(fg["date"])
    fg = fg[["date", "value", "classification"]].copy()
    fg.rename(columns={"value": "fg_value", "classification": "fg_class"}, inplace=True)
    fg.drop_duplicates("date", inplace=True)

    hist = pd.read_csv(os.path.join(DATA_DIR, "historical_data.csv"))
    hist["date"] = pd.to_datetime(
        hist["Timestamp IST"], format="%d-%m-%Y %H:%M", errors="coerce"
    ).dt.normalize()

    hist.rename(columns={
        "Account":        "account",
        "Coin":           "coin",
        "Execution Price":"exec_price",
        "Size USD":       "size_usd",
        "Side":           "side",
        "Direction":      "direction",
        "Closed PnL":     "closed_pnl",
        "Start Position": "start_position",
    }, inplace=True)

    hist["closed_pnl"] = pd.to_numeric(hist["closed_pnl"], errors="coerce").fillna(0)
    hist["size_usd"]   = pd.to_numeric(hist["size_usd"],   errors="coerce").fillna(0)

    # Only closing trades (non-zero PnL)
    closing = hist[hist["closed_pnl"] != 0].copy()
    closing = closing.merge(fg, on="date", how="left")
    closing.dropna(subset=["fg_class"], inplace=True)

    print(f"  F&G index  : {len(fg):,} days  ({fg['date'].min().date()} -> {fg['date'].max().date()})")
    print(f"  All trades : {len(hist):,} rows")
    print(f"  Closing    : {len(closing):,} trades matched to F&G")

    return fg, hist, closing


# -----------------------------------------------------------------------
# 2. OVERVIEW STATS
# -----------------------------------------------------------------------
def overview_stats(closing):
    print("\n" + DIV)
    print("  OVERVIEW STATISTICS")
    print(DIV)

    total_pnl = closing["closed_pnl"].sum()
    avg_pnl   = closing["closed_pnl"].mean()
    win_rate  = (closing["closed_pnl"] > 0).mean() * 100
    n_wallets = closing["account"].nunique()
    n_coins   = closing["coin"].nunique()

    print(f"  Total closing trades : {len(closing):,}")
    print(f"  Net PnL              : ${total_pnl:,.2f}")
    print(f"  Avg PnL / trade      : ${avg_pnl:.2f}")
    print(f"  Win rate             : {win_rate:.1f}%")
    print(f"  Unique wallets       : {n_wallets}")
    print(f"  Unique coins         : {n_coins}")

    daily = (
        closing.groupby("date")
        .agg(
            wr=("closed_pnl", lambda x: (x > 0).mean() * 100),
            fg=("fg_value", "mean"),
        )
        .dropna()
    )
    r, p = stats.pearsonr(daily["fg"], daily["wr"])
    print(f"\n  F&G <-> Daily WR Pearson r : {r:.3f}  (p={p:.4g})")

    return daily


# -----------------------------------------------------------------------
# 3. BY-SENTIMENT BREAKDOWN
# -----------------------------------------------------------------------
def sentiment_breakdown(closing):
    print("\n" + DIV)
    print("  BY-SENTIMENT BREAKDOWN")
    print(DIV)

    rows = []
    for sent in SENT_ORDER:
        sub = closing[closing["fg_class"] == sent]["closed_pnl"]
        sz  = closing[closing["fg_class"] == sent]["size_usd"]
        rows.append({
            "sentiment":   sent,
            "trade_count": len(sub),
            "total_pnl":   sub.sum(),
            "avg_pnl":     sub.mean(),
            "median_pnl":  sub.median(),
            "p10_pnl":     sub.quantile(0.10),
            "p90_pnl":     sub.quantile(0.90),
            "win_rate":    (sub > 0).mean() * 100,
            "avg_size":    sz.mean(),
        })

    by_sent = pd.DataFrame(rows).set_index("sentiment")
    print(by_sent[["trade_count","total_pnl","avg_pnl","win_rate","avg_size"]].to_string(
        float_format="%.2f"))
    return by_sent


# -----------------------------------------------------------------------
# 4. LONG vs SHORT
# -----------------------------------------------------------------------
def long_short_breakdown(closing):
    print("\n" + DIV)
    print("  LONG vs SHORT by SENTIMENT")
    print(DIV)

    closing2 = closing.copy()
    closing2["pos_type"] = closing2["direction"].str.strip().str.title().map(
        {"Buy": "Long", "Sell": "Short"})
    ls = closing2[closing2["pos_type"].isin(["Long", "Short"])].copy()

    rows = []
    for sent in SENT_ORDER:
        for pos in ["Long", "Short"]:
            sub = ls[(ls["fg_class"] == sent) & (ls["pos_type"] == pos)]["closed_pnl"]
            if len(sub) == 0:
                continue
            rows.append({
                "fg_class": sent,
                "pos_type": pos,
                "count":    len(sub),
                "avg_pnl":  sub.mean(),
                "win_rate": (sub > 0).mean() * 100,
            })

    ls_by = pd.DataFrame(rows)
    print(ls_by.to_string(index=False, float_format="%.2f"))
    return ls_by


# -----------------------------------------------------------------------
# 5. TOP TRADERS
# -----------------------------------------------------------------------
def top_traders(closing, n=10):
    print("\n" + DIV)
    print(f"  TOP {n} TRADERS")
    print(DIV)

    rows = []
    for acct, grp in closing.groupby("account"):
        pnl = grp["closed_pnl"]
        rows.append({
            "account":  acct,
            "total_pnl": pnl.sum(),
            "count":     len(pnl),
            "win_rate":  (pnl > 0).mean() * 100,
            "avg_pnl":   pnl.mean(),
        })

    leaders = (
        pd.DataFrame(rows)
        .sort_values("total_pnl", ascending=False)
        .head(n)
        .set_index("account")
    )
    print(leaders.to_string(float_format="%.2f"))
    return leaders


# -----------------------------------------------------------------------
# 6. TOP COINS
# -----------------------------------------------------------------------
def top_coins(closing, n=10):
    print("\n" + DIV)
    print(f"  TOP {n} COINS BY PnL")
    print(DIV)

    rows = []
    for coin, grp in closing.groupby("coin"):
        pnl = grp["closed_pnl"]
        rows.append({
            "coin":      coin,
            "total_pnl": pnl.sum(),
            "count":     len(pnl),
            "win_rate":  (pnl > 0).mean() * 100,
        })

    coins = (
        pd.DataFrame(rows)
        .sort_values("total_pnl", ascending=False)
        .head(n)
        .set_index("coin")
    )
    print(coins.to_string(float_format="%.2f"))
    return coins


# -----------------------------------------------------------------------
# 7. MONTHLY TIMELINE
# -----------------------------------------------------------------------
def monthly_timeline(closing):
    closing2 = closing.copy()
    closing2["ym"] = closing2["date"].dt.to_period("M")

    rows = []
    for ym, grp in closing2.groupby("ym"):
        pnl = grp["closed_pnl"]
        rows.append({
            "ym_str": str(ym),
            "pnl":    pnl.sum(),
            "wr":     (pnl > 0).mean() * 100,
            "fg":     grp["fg_value"].mean(),
        })

    return pd.DataFrame(rows).sort_values("ym_str")


# -----------------------------------------------------------------------
# CHART 1: Win Rate bars
# -----------------------------------------------------------------------
def chart_winrate(by_sent):
    fig, ax = plt.subplots(figsize=(10, 4), facecolor=DARK_BG)
    ax.set_facecolor(DARK_CARD)

    labels = [s.replace("Extreme ", "Ext. ") for s in SENT_ORDER]
    wr     = by_sent["win_rate"].values
    clrs   = [COLORS[s] for s in SENT_ORDER]

    bars = ax.barh(labels, wr, color=[c + "55" for c in clrs],
                   edgecolor=clrs, linewidth=1.5, height=0.55)
    for bar, val, c in zip(bars, wr, clrs):
        ax.text(val + 0.4, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", ha="left",
                fontsize=10, color=c, fontweight="bold")

    ax.set_xlabel("Win Rate (%)", color="#8b92a5")
    ax.set_title("Win Rate by Sentiment Regime", color="#e8eaf0", fontsize=13, pad=12)
    ax.set_xlim(0, 105)
    ax.axvline(80, color="#555e72", linewidth=1, linestyle="--")
    ax.grid(axis="x", alpha=0.3)
    ax.tick_params(axis="y", labelcolor="#e8eaf0")
    plt.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "01_winrate_by_sentiment.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] Chart 1: Win Rate by Sentiment")


# -----------------------------------------------------------------------
# CHART 2: Avg PnL per trade
# -----------------------------------------------------------------------
def chart_avg_pnl(by_sent):
    fig, ax = plt.subplots(figsize=(10, 4), facecolor=DARK_BG)
    ax.set_facecolor(DARK_CARD)

    labels = [s.replace("Extreme ", "Ext. ") for s in SENT_ORDER]
    vals   = by_sent["avg_pnl"].values
    clrs   = [COLORS[s] for s in SENT_ORDER]

    bars = ax.bar(labels, vals, color=[c + "33" for c in clrs],
                  edgecolor=clrs, linewidth=1.5, width=0.55)
    for bar, val, c in zip(bars, vals, clrs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1,
                f"${val:.0f}", ha="center", va="bottom",
                fontsize=10, color=c, fontweight="bold")

    ax.set_ylabel("Avg PnL per Trade (USD)", color="#8b92a5")
    ax.set_title("Average PnL per Trade by Sentiment", color="#e8eaf0", fontsize=13, pad=12)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "02_avg_pnl_by_sentiment.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] Chart 2: Avg PnL by Sentiment")


# -----------------------------------------------------------------------
# CHART 3: Monthly PnL + F&G overlay
# -----------------------------------------------------------------------
def chart_monthly(monthly):
    fig, ax1 = plt.subplots(figsize=(14, 5), facecolor=DARK_BG)
    ax1.set_facecolor(DARK_CARD)
    ax2 = ax1.twinx()

    x    = range(len(monthly))
    pnls = monthly["pnl"].values
    clrs = ["#22c55e55" if v >= 0 else "#ef444455" for v in pnls]
    ecs  = ["#22c55e"   if v >= 0 else "#ef4444"   for v in pnls]

    ax1.bar(x, pnls, color=clrs, edgecolor=ecs, linewidth=1, width=0.7)
    ax1.set_ylabel("Monthly Net PnL (USD)", color="#22c55e")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"${v/1e6:.1f}M" if abs(v) >= 1e6 else f"${v/1e3:.0f}K"))

    ax2.plot(x, monthly["fg"].values, color="#f59e0b", linewidth=2.5,
             marker="o", markersize=4, label="Avg F&G Index")
    ax2.fill_between(x, monthly["fg"].values, alpha=0.08, color="#f59e0b")
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Avg Fear & Greed Index", color="#f59e0b")

    ax1.set_xticks(list(x))
    ax1.set_xticklabels(monthly["ym_str"].tolist(), rotation=45, ha="right",
                        color="#555e72", fontsize=9)
    ax1.set_title("Monthly PnL vs Bitcoin Fear & Greed Index",
                  color="#e8eaf0", fontsize=13, pad=12)
    ax1.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper left", framealpha=0.2, labelcolor="#f59e0b")
    plt.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "03_monthly_pnl_vs_fg.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] Chart 3: Monthly PnL vs F&G")


# -----------------------------------------------------------------------
# CHART 4: Heatmap (Long/Short x Sentiment)
# -----------------------------------------------------------------------
def chart_heatmap(ls_by):
    wr_data  = {"Long": {}, "Short": {}}
    pnl_data = {"Long": {}, "Short": {}}
    for _, row in ls_by.iterrows():
        wr_data[row["pos_type"]][row["fg_class"]]  = row["win_rate"]
        pnl_data[row["pos_type"]][row["fg_class"]] = row["avg_pnl"]

    wr_pivot  = pd.DataFrame(wr_data).T.reindex(columns=SENT_ORDER)
    pnl_pivot = pd.DataFrame(pnl_data).T.reindex(columns=SENT_ORDER)

    # Shorten column names
    short_cols = [s.replace("Extreme ", "Ext. ") for s in SENT_ORDER]
    wr_pivot.columns  = short_cols
    pnl_pivot.columns = short_cols

    fig, axes = plt.subplots(1, 2, figsize=(14, 3.5), facecolor=DARK_BG)

    sns.heatmap(wr_pivot,  ax=axes[0], annot=True, fmt=".1f",
                cmap="RdYlGn", linewidths=0.5, linecolor="#0a0c10",
                vmin=65, vmax=95, cbar_kws={"label": "Win Rate (%)"},
                annot_kws={"size": 12, "weight": "bold"})
    axes[0].set_title("Win Rate % -- Long vs Short x Sentiment",
                      color="#e8eaf0", fontsize=11, pad=10)
    axes[0].tick_params(colors="#8b92a5")

    sns.heatmap(pnl_pivot, ax=axes[1], annot=True, fmt=".0f",
                cmap="RdYlGn", linewidths=0.5, linecolor="#0a0c10",
                cbar_kws={"label": "Avg PnL (USD)"},
                annot_kws={"size": 12, "weight": "bold"})
    axes[1].set_title("Avg PnL (USD) -- Long vs Short x Sentiment",
                      color="#e8eaf0", fontsize=11, pad=10)
    axes[1].tick_params(colors="#8b92a5")

    fig.patch.set_facecolor(DARK_BG)
    plt.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "04_heatmap_ls_sentiment.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] Chart 4: L/S Heatmap")


# -----------------------------------------------------------------------
# CHART 5: PnL distribution
# -----------------------------------------------------------------------
def chart_distribution(by_sent):
    fig, ax = plt.subplots(figsize=(11, 4.5), facecolor=DARK_BG)
    ax.set_facecolor(DARK_CARD)

    x      = np.arange(len(SENT_ORDER))
    width  = 0.2
    labels = [s.replace("Extreme ", "Ext. ") for s in SENT_ORDER]

    metrics = [
        ("p10_pnl",  "P10 (loss)", "#ef4444"),
        ("median_pnl","Median",    "#f59e0b"),
        ("avg_pnl",  "Mean",       "#3b82f6"),
        ("p90_pnl",  "P90",        "#22c55e"),
    ]

    for i, (col, label, color) in enumerate(metrics):
        vals   = by_sent[col].values
        offset = (i - 1.5) * width
        ax.bar(x + offset, vals, width=width, color=color + "44",
               edgecolor=color, linewidth=1.2, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("PnL (USD)", color="#8b92a5")
    ax.set_title("PnL Distribution by Sentiment (P10 / Median / Mean / P90)",
                 color="#e8eaf0", fontsize=12, pad=12)
    ax.legend(labelcolor="#8b92a5", framealpha=0.2)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "05_pnl_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] Chart 5: PnL Distribution")


# -----------------------------------------------------------------------
# CHART 6: Scatter daily WR vs F&G
# -----------------------------------------------------------------------
def chart_scatter(daily):
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=DARK_BG)
    ax.set_facecolor(DARK_CARD)

    def cm(v):
        if v < 25:  return "#ef4444"
        if v < 45:  return "#f97316"
        if v < 55:  return "#6b7280"
        if v < 75:  return "#22c55e"
        return "#10b981"

    colors = [cm(v) for v in daily["fg"].values]
    ax.scatter(daily["fg"], daily["wr"], c=colors, s=60, alpha=0.75, edgecolors="none")

    m, b, r, p, _ = stats.linregress(daily["fg"], daily["wr"])
    xr = np.linspace(daily["fg"].min(), daily["fg"].max(), 100)
    ax.plot(xr, m * xr + b, color="#f59e0b", linewidth=1.5,
            linestyle="--", label=f"Regression  r={r:.3f}")

    ax.set_xlabel("Fear & Greed Index Value", color="#8b92a5")
    ax.set_ylabel("Daily Win Rate (%)", color="#8b92a5")
    ax.set_title(f"Daily Win Rate vs F&G Index (Pearson r = {r:.3f})",
                 color="#e8eaf0", fontsize=12, pad=12)
    ax.legend(labelcolor="#8b92a5", framealpha=0.2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "06_scatter_wr_vs_fg.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] Chart 6: Scatter WR vs F&G")


# -----------------------------------------------------------------------
# CHART 7: Top coins
# -----------------------------------------------------------------------
def chart_top_coins(coins):
    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor=DARK_BG)
    ax.set_facecolor(DARK_CARD)

    palette = ["#3b82f6","#6366f1","#8b5cf6","#a78bfa","#22c55e",
               "#10b981","#f59e0b","#f97316","#ef4444","#ec4899"]

    labels = coins.index.tolist()[:10]
    vals   = coins["total_pnl"].values[:10]

    bars = ax.bar(labels, vals,
                  color=[c + "44" for c in palette[:len(labels)]],
                  edgecolor=palette[:len(labels)],
                  linewidth=1.5, width=0.55)

    for bar, val, c in zip(bars, vals, palette):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 5000,
                f"${val/1e6:.2f}M", ha="center", va="bottom",
                fontsize=9, color=c, fontweight="bold")

    ax.set_ylabel("Total PnL (USD)", color="#8b92a5")
    ax.set_title("Top 10 Coins by Total PnL", color="#e8eaf0", fontsize=12, pad=12)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"${v/1e6:.1f}M" if abs(v) >= 1e6 else f"${v/1e3:.0f}K"))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "07_top_coins_pnl.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] Chart 7: Top Coins")


# -----------------------------------------------------------------------
# CHART 8: Top traders
# -----------------------------------------------------------------------
def chart_top_traders(leaders):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), facecolor=DARK_BG)
    ax1.set_facecolor(DARK_CARD)
    ax2.set_facecolor(DARK_CARD)

    n        = len(leaders)
    lbl      = [f"T{i+1}" for i in range(n)]
    pnl_vals = leaders["total_pnl"].values
    wr_vals  = leaders["win_rate"].values
    cnt_vals = leaders["count"].values

    palette = ["#3b82f6","#6366f1","#8b5cf6","#a78bfa","#22c55e",
               "#10b981","#f59e0b","#f97316","#ef4444","#ec4899"]

    ax1.barh(lbl[::-1], pnl_vals[::-1],
             color=[c + "44" for c in palette[:n][::-1]],
             edgecolor=palette[:n][::-1], linewidth=1.2, height=0.6)
    ax1.set_xlabel("Total PnL (USD)", color="#8b92a5")
    ax1.set_title("Top Trader PnL", color="#e8eaf0", fontsize=12)
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"${v/1e6:.1f}M"))
    ax1.grid(axis="x", alpha=0.3)

    ax2.scatter(cnt_vals, wr_vals,
                c=[c + "cc" for c in palette[:n]],
                s=120, edgecolors="none", zorder=3)
    for i, (cnt, wr, lb) in enumerate(zip(cnt_vals, wr_vals, lbl)):
        ax2.annotate(lb, (cnt, wr), fontsize=8, color="#8b92a5",
                     xytext=(4, 3), textcoords="offset points")
    ax2.set_xlabel("Trade Count", color="#8b92a5")
    ax2.set_ylabel("Win Rate (%)", color="#8b92a5")
    ax2.set_title("Win Rate vs Trade Volume", color="#e8eaf0", fontsize=12)
    ax2.grid(alpha=0.3)

    fig.patch.set_facecolor(DARK_BG)
    plt.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "08_top_traders.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] Chart 8: Top Traders")


# -----------------------------------------------------------------------
# KEY FINDINGS
# -----------------------------------------------------------------------
def print_findings(by_sent, ls_by):
    print("\n" + DIV)
    print("  KEY FINDINGS")
    print(DIV)

    best_wr_sent  = by_sent["win_rate"].idxmax()
    worst_wr_sent = by_sent["win_rate"].idxmin()
    best_pnl_sent = by_sent["avg_pnl"].idxmax()

    print(f"\n  Best win rate sentiment  : {best_wr_sent}  ({by_sent.loc[best_wr_sent, 'win_rate']:.1f}%)")
    print(f"  Worst win rate sentiment : {worst_wr_sent}  ({by_sent.loc[worst_wr_sent, 'win_rate']:.1f}%)")
    print(f"  Best avg PnL sentiment   : {best_pnl_sent}  (${by_sent.loc[best_pnl_sent, 'avg_pnl']:.2f})")

    print("\n" + DIV)
    print("  STRATEGIC RECOMMENDATIONS")
    print(DIV)
    print("""
  1. CONTRARIAN LONG on FEAR
     Highest win rate ~89%+ and good avg PnL
     When fear dominates, crowd is oversold -- Long entries rewarded.

  2. SHORT DURING FEAR for MAX RETURN
     Captures intra-fear downside momentum. For skilled traders.

  3. MOMENTUM LONG in EXTREME GREED
     High win rate -- ride the wave, use tight stop-losses.

  4. AVOID SHORT DURING GREED
     Worst win rate combo -- fighting momentum is the costliest mistake.

  RULE:
    F&G < 30 -> Scale Long exposure 1.5x
    F&G > 70 -> Reduce Short 50%, prefer Long-momentum only
""")


# -----------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------
def main():
    print("\n" + DIV)
    print("  HYPERLIQUID x BITCOIN FEAR & GREED ANALYSIS")
    print("  Primetrade.ai Assignment -- V Hemanth Kumar")
    print(DIV)

    fg, hist, closing = load_data()
    daily   = overview_stats(closing)
    by_sent = sentiment_breakdown(closing)
    ls_by   = long_short_breakdown(closing)
    leaders = top_traders(closing)
    coins   = top_coins(closing)
    monthly = monthly_timeline(closing)

    print("\n" + DIV)
    print("  GENERATING CHARTS ...")
    print(DIV)
    chart_winrate(by_sent)
    chart_avg_pnl(by_sent)
    chart_monthly(monthly)
    chart_heatmap(ls_by)
    chart_distribution(by_sent)
    chart_scatter(daily)
    chart_top_coins(coins)
    chart_top_traders(leaders)

    print_findings(by_sent, ls_by)
    print(f"\n  All charts saved to: {CHARTS_DIR}")
    print("  Analysis complete!\n")


if __name__ == "__main__":
    main()
