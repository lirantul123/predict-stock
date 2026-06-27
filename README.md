# PredictStock AI

A multi-stock predictive dashboard built with **Streamlit**, **yfinance**, and **scikit-learn**. Pick any popular ticker (or enter your own), view live metrics, and get ML-powered price forecasts for tomorrow, two days out, or any future trading date up to ~12 weeks.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red)

---

## Features

| Feature | Description |
|---------|-------------|
| **Multi-stock tracking** | Quick watchlist (AAPL, NVDA, MSFT, GOOG, TSLA, AMZN, META) or any custom ticker |
| **Live metrics** | Current close, previous close, volume, period high/low |
| **ML forecasts** | Linear Regression with lag features, 5-day MA, and volatility |
| **Custom date picker** | Forecast any future trading date up to 60 sessions (~12 weeks) |
| **Market calendar** | Visual NYSE schedule — weekends, holidays, session hours (9:30 AM – 4:00 PM ET) |
| **Candlestick chart** | Professional OHLC chart with 5-day MA, volume, and forecast overlay |
| **Model insights** | Plain-language explanation of how predictions are made |

---

## Quick Start

### 1. Clone / open the project

```bash
cd predict-stock
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

The dashboard opens at **http://localhost:8501**.

To stop: press `Ctrl + C` in the terminal.

---

## How to Use

### Pick a stock
- Use **Quick Watchlist** chips in the sidebar, or
- Type a ticker in the **Quick controls** bar (e.g. `NVDA`)

### Set a forecast date
- Use the **Forecast date** picker in the Quick controls bar
- Weekends and holidays auto-adjust to the next open session
- Changing the stock resets the date to the next trading day

### Read predictions
- **Overview tab** — Custom forecast + quick Tomorrow / 2-Days Out cards
- **Direction** — `HIGH (UP)` (green) or `LOW (DOWN)` (red)
- Shows price target, dollar change, and % shift

### Price chart
- **Pan & drag** — default mode; click and drag to move the chart
- **Zoom to box** — draw a rectangle to zoom into a region
- **Scroll wheel** — zoom in/out
- **Toolbar** — use the ↺ button to reset the view
- **Live price line** — dashed blue line when live quote differs from last candle

### Market calendar
- **Market Calendar tab** — color-coded month view
  - 🟢 Green = open session (9:30 AM – 4:00 PM ET)
  - ⬜ Gray = weekend
  - 🔴 Red = NYSE holiday

---

## How the Model Works

1. Downloads ~3 years of daily OHLCV data from Yahoo Finance
2. Engineers features:
   - **Lag 1/2/3** — previous closing prices
   - **5-Day MA** — short-term trend
   - **5-Day Volatility** — recent price stability
3. Trains a separate **Linear Regression** model per forecast horizon
4. Predicts the closing price for your chosen trading date

**Live prices:** The dashboard uses Yahoo Finance **live quotes** for the main price display (matching brokers/TradingView). Historical candles use **unadjusted** OHLC for completed sessions only — incomplete today bars with missing close are excluded.

> **Note:** Predictions are for educational purposes only — not financial advice.

---

## Project Structure

```
predict-stock/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── .gitignore
```

---

## Dependencies

- [Streamlit](https://streamlit.io/) — web dashboard
- [yfinance](https://github.com/ranaroussi/yfinance) — market data
- [scikit-learn](https://scikit-learn.org/) — Linear Regression
- [Plotly](https://plotly.com/python/) — interactive charts
- [pandas](https://pandas.pydata.org/) / [numpy](https://numpy.org/) — data processing

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` inside the venv |
| Ticker not found | Check the symbol is valid (e.g. `GOOG` not `GOOGL` if using `GOOG`) |
| Stale data | Click **↻ Refresh data** in the sidebar |
| Port in use | Run `streamlit run app.py --server.port 8502` |

---

## License

MIT — use freely for learning and personal projects.
