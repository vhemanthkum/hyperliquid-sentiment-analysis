# 📊 Hyperliquid × Bitcoin Fear & Greed — Sentiment Alpha Analysis

> **Primetrade.ai Data Science Assignment**  
> *Exploring the relationship between Bitcoin market sentiment and trader performance on Hyperliquid*

---

## 🔍 Project Overview

This project investigates whether the **Bitcoin Fear & Greed Index** can serve as a meaningful **alpha signal** for traders operating on Hyperliquid — one of the largest decentralised perpetuals exchanges.

We merged **211K+ trade records** spanning December 2023 to May 2025 with daily sentiment data and uncovered structural patterns that drive smarter position sizing and directional decisions.

---

## 📁 Repository Structure

```
hyperliquid-sentiment-analysis/
│
├── data/
│   ├── historical_data.csv       # Hyperliquid trade history (47 MB)
│   └── fear_greed_index.csv      # Bitcoin F&G daily index
│
├── charts/                       # All generated visualisations (PNG)
│   ├── 01_winrate_by_sentiment.png
│   ├── 02_avg_pnl_by_sentiment.png
│   ├── 03_monthly_pnl_vs_fg.png
│   ├── 04_heatmap_ls_sentiment.png
│   ├── 05_pnl_distribution.png
│   ├── 06_scatter_wr_vs_fg.png
│   ├── 07_top_coins_pnl.png
│   └── 08_top_traders.png
│
├── notebooks/
│   └── analysis.ipynb            # Full Jupyter notebook walkthrough
│
├── analysis.py                   # Standalone Python analysis script
├── dashboard.html                # Interactive dashboard (no server needed)
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the analysis

```bash
python analysis.py
```

This prints all key statistics and saves 8 charts to `charts/`.

### 3. View the interactive dashboard

Open `dashboard.html` in any modern browser — **no server or dependencies required**.

---

## 📊 Datasets

| Dataset | Source | Rows | Columns |
|---|---|---|---|
| Historical Trader Data | Hyperliquid | 211,224 | account, coin, exec_price, size_usd, side, direction, closed_pnl, timestamp … |
| Bitcoin Fear & Greed Index | Alternative.me | ~3,000 | date, value, classification |

**Sentiment classes:** Extreme Fear · Fear · Neutral · Greed · Extreme Greed

---

## 🔑 Key Findings

### Finding 1 — Sentiment regime is a meaningful alpha signal

| Sentiment | Trade Count | Avg PnL | Win Rate |
|---|---|---|---|
| Extreme Fear | 10,406 | $71.03 | 76.2% |
| Fear | 29,808 | **$112.63** | **87.3%** |
| Neutral | 18,159 | $71.20 | 82.4% |
| Greed | 25,176 | $85.40 | 76.9% |
| Extreme Greed | 20,853 | **$130.21** | **89.2%** |

Win rates swing from **76.2% → 89.2%** and avg PnL ranges from **$71 → $130** — purely from the sentiment classification.

---

### Finding 2 — Long + Fear = Best Risk-Adjusted Setup

| Position | Sentiment | Win Rate | Avg PnL |
|---|---|---|---|
| **Long** | **Fear** | **89.9%** | $84 |
| Short | Fear | 86.2% | **$207.9** |
| Long | Extreme Greed | 88.8% | $61.8 |
| **Short** | **Greed** | **68.9%** ⚠️ | $54.1 |

> **Contrarian rule:** When the crowd is most fearful, Long entries are rewarded with the highest win rate in the entire dataset.

---

### Finding 3 — Low daily correlation ≠ signal is useless

The Pearson correlation between daily F&G index value and daily win rate is **r = −0.098** (weak). However, the **within-class structural patterns** are strong and consistent across 10K–30K trades per class. The signal lives in the **regime type**, not the raw daily value.

---

### Finding 4 — Top traders size down during Greed

| Sentiment | Avg Trade Size |
|---|---|
| Fear | **$8,041** |
| Extreme Greed | **$2,779** |

The most profitable wallets use **Kelly Criterion-like behaviour** — sizing up when others are fearful, taking smaller positions during euphoria.

---

## 🎯 Strategic Recommendations

### ✅ Strategy 1 — Contrarian Long on Fear
Enter **Long positions** when F&G < 45 (Fear / Extreme Fear).  
Win rate: **89.9%** | Avg PnL: **$84/trade**

### ✅ Strategy 2 — Short During Fear for Max Return  
For skilled traders: **Short into Fear** momentum.  
Win rate: **86.2%** | Avg PnL: **$207.9/trade**

### ✅ Strategy 3 — Ride Momentum During Extreme Greed
**Long positions** during Extreme Greed with tight stops.  
Win rate: **88.8%** | Size conservatively.

### ❌ Avoid — Short During Greed
Win rate drops to **68.9%** — the only combo below 70%.  
Fighting upward momentum is the costliest single mistake.

---

### 📐 Recommended Rule Set

```
IF F&G < 30 (Fear / Extreme Fear):
    → Increase Long exposure by 1.5× normal size

IF F&G > 70 (Greed / Extreme Greed):
    → Reduce Short exposure by 50%
    → Switch to Long momentum plays only
    → Avoid naked Shorts

IF 30 ≤ F&G ≤ 70 (Neutral zone):
    → Trade normal sizing
    → No sentiment-based bias
```

---

## 🏆 Top Traders Leaderboard

| Rank | Wallet (truncated) | Total PnL | Trades | Win Rate |
|---|---|---|---|---|
| 1 | 0xb1231a…ed23 | $2.14M | 6,279 | 79.1% |
| 2 | 0x083384…2012 | $1.60M | 1,732 | 79.3% |
| 3 | 0xbaaaf6…64 | $0.94M | 9,997 | **99.1%** |
| 4 | 0x513b86…4ff1 | $0.84M | 5,482 | 89.5% |
| 5 | 0xbee170…9aab | $0.84M | 22,551 | 76.3% |

---

## 🪙 Top Coins by PnL

| Coin | Total PnL | Win Rate |
|---|---|---|
| @107 | $2.78M | 81.7% |
| HYPE | $1.95M | 88.2% |
| SOL | $1.64M | 83.9% |
| ETH | $1.32M | 76.8% |
| BTC | $0.87M | 83.1% |

---

## 📈 Charts Gallery

| Chart | Description |
|---|---|
| `01_winrate_by_sentiment.png` | Horizontal bar chart — win rate per sentiment regime |
| `02_avg_pnl_by_sentiment.png` | Bar chart — average PnL per trade by sentiment |
| `03_monthly_pnl_vs_fg.png` | Dual-axis: monthly PnL bars + F&G line overlay |
| `04_heatmap_ls_sentiment.png` | 2×5 heatmap: Long/Short × Sentiment (Win Rate & Avg PnL) |
| `05_pnl_distribution.png` | Grouped bar: P10 / Median / Mean / P90 per sentiment |
| `06_scatter_wr_vs_fg.png` | Scatter: daily win rate vs F&G index with regression |
| `07_top_coins_pnl.png` | Bar chart — top 10 coins by cumulative PnL |
| `08_top_traders.png` | Leaderboard bar + Win-Rate vs Trade-Count scatter |

---

## 🛠 Tech Stack

- **Python 3.11+** — `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`
- **HTML/CSS/JavaScript** — Chart.js v4 dashboard (zero dependencies)
- **Data** — CSV files from Hyperliquid and Alternative.me

---

## 👤 Author

**V Hemanth Kumar**  
Data Science Candidate | Primetrade.ai Assignment  
June 2026

---

*Dataset covers December 2023 – May 2025 | 211,224 total trades | 32 unique wallets | 246 trading pairs*
