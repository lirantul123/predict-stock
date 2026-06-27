"""
Multi-Stock Predictive Dashboard
Streamlit + yfinance + scikit-learn Linear Regression
"""

from __future__ import annotations

import calendar
import warnings
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    Holiday,
    GoodFriday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
)
from pandas.tseries.offsets import BDay
from sklearn.linear_model import LinearRegression

# ---------------------------------------------------------------------------
# Suppress noisy library warnings for a polished UI
# ---------------------------------------------------------------------------
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", message=".*urllib3.*")
warnings.filterwarnings("ignore", category=FutureWarning)

POPULAR_TICKERS = ["AAPL", "NVDA", "MSFT", "GOOG", "TSLA", "AMZN", "META"]
TICKER_LABELS = {
    "AAPL": "Apple",
    "NVDA": "NVIDIA",
    "MSFT": "Microsoft",
    "GOOG": "Alphabet",
    "TSLA": "Tesla",
    "AMZN": "Amazon",
    "META": "Meta",
}
FEATURE_COLS = ["lag_1", "lag_2", "lag_3", "ma_5", "volatility"]
HISTORY_YEARS = 3
CHART_MONTHS_DEFAULT = 6
MAX_FORECAST_BDAYS = 60  # ~12 weeks of trading sessions

ET = ZoneInfo("America/New_York")
MARKET_OPEN_HOUR, MARKET_OPEN_MIN = 9, 30
MARKET_CLOSE_HOUR, MARKET_CLOSE_MIN = 16, 0
SESSION_HOURS_LABEL = "9:30 AM – 4:00 PM ET"

PLOTLY_CHART_CONFIG = {
    "scrollZoom": True,
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    "responsive": True,
}


@dataclass(frozen=True)
class LiveQuote:
    """Real-time market quote (matches broker / TradingView-style live prices)."""

    current_price: float
    previous_close: float
    volume: int | None
    currency: str

    @property
    def day_change(self) -> float:
        return self.current_price - self.previous_close

    @property
    def day_change_pct(self) -> float:
        if not self.previous_close:
            return 0.0
        return (self.day_change / self.previous_close) * 100

THEME = {
    "bg": "#070b14",
    "surface": "#0f1629",
    "surface2": "#151e34",
    "border": "rgba(148, 163, 184, 0.14)",
    "text": "#f1f5f9",
    "muted": "#94a3b8",
    "accent": "#3b82f6",
    "accent2": "#6366f1",
    "up": "#22c55e",
    "up_bg": "rgba(34, 197, 94, 0.12)",
    "down": "#ef4444",
    "down_bg": "rgba(239, 68, 68, 0.12)",
    "gold": "#f59e0b",
}


# ---------------------------------------------------------------------------
# Page config & global styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PredictStock AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

    :root {{
        --bg: {THEME["bg"]};
        --surface: {THEME["surface"]};
        --surface2: {THEME["surface2"]};
        --border: {THEME["border"]};
        --text: {THEME["text"]};
        --muted: {THEME["muted"]};
        --accent: {THEME["accent"]};
        --accent2: {THEME["accent2"]};
        --up: {THEME["up"]};
        --down: {THEME["down"]};
    }}

    .stApp {{
        background:
            radial-gradient(ellipse 80% 50% at 50% -20%, rgba(59,130,246,0.18), transparent),
            radial-gradient(ellipse 60% 40% at 100% 0%, rgba(99,102,241,0.12), transparent),
            linear-gradient(180deg, #070b14 0%, #0a1020 100%);
        color: var(--text);
        font-family: 'Inter', sans-serif;
    }}

    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #0b1120 0%, #0f172a 100%);
        border-right: 1px solid var(--border);
    }}
    [data-testid="stSidebar"] .block-container {{
        padding-top: 1.5rem;
    }}

    # Keep Streamlit header visible so the sidebar reopen (›) control works
    #MainMenu, footer {{ visibility: hidden; }}
    header[data-testid="stHeader"] {{
        visibility: visible !important;
        background: rgba(7, 11, 20, 0.85);
        backdrop-filter: blur(8px);
    }}
    [data-testid="stSidebarCollapsedControl"] {{
        visibility: visible !important;
        display: flex !important;
        color: #e2e8f0 !important;
        background: rgba(59,130,246,0.2) !important;
        border-radius: 8px;
    }}
    .block-container {{
        padding-top: 1.25rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }}

    .hero {{
        background: linear-gradient(135deg, rgba(59,130,246,0.14) 0%, rgba(99,102,241,0.08) 50%, rgba(15,23,42,0.6) 100%);
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.25rem;
        position: relative;
        overflow: hidden;
    }}
    .hero::before {{
        content: "";
        position: absolute;
        top: -40%;
        right: -5%;
        width: 280px;
        height: 280px;
        background: radial-gradient(circle, rgba(59,130,246,0.15) 0%, transparent 70%);
        pointer-events: none;
    }}
    .hero-title {{
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        margin: 0 0 0.35rem 0;
        background: linear-gradient(90deg, #fff 0%, #cbd5e1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}
    .hero-sub {{
        color: var(--muted);
        font-size: 0.95rem;
        margin: 0;
        max-width: 680px;
        line-height: 1.55;
    }}
    .live-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        background: rgba(34,197,94,0.12);
        border: 1px solid rgba(34,197,94,0.35);
        color: #4ade80;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.75rem;
    }}
    .live-dot {{
        width: 7px; height: 7px;
        background: #22c55e;
        border-radius: 50%;
        box-shadow: 0 0 8px #22c55e;
        animation: pulse 2s infinite;
    }}
    @keyframes pulse {{
        0%, 100% {{ opacity: 1; transform: scale(1); }}
        50% {{ opacity: 0.55; transform: scale(0.85); }}
    }}

    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.85rem;
        margin-bottom: 1.1rem;
    }}
    @media (max-width: 1100px) {{
        .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
    }}
    .kpi-card {{
        background: linear-gradient(160deg, rgba(21,30,52,0.95) 0%, rgba(15,22,41,0.85) 100%);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.1rem 1.2rem;
        min-height: 108px;
        transition: border-color 0.2s, transform 0.2s;
    }}
    .kpi-card:hover {{
        border-color: rgba(59,130,246,0.35);
        transform: translateY(-1px);
    }}
    .kpi-label {{
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--muted);
        margin-bottom: 0.45rem;
    }}
    .kpi-value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.55rem;
        font-weight: 700;
        color: var(--text);
        line-height: 1.1;
    }}
    .kpi-delta {{
        font-size: 0.82rem;
        font-weight: 600;
        margin-top: 0.4rem;
    }}
    .kpi-delta.up {{ color: var(--up); }}
    .kpi-delta.down {{ color: var(--down); }}
    .kpi-delta.neutral {{ color: var(--muted); }}

    .signal-banner {{
        border-radius: 16px;
        padding: 1rem 1.25rem;
        margin-bottom: 1.1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        border: 1px solid var(--border);
    }}
    .signal-banner.bullish {{
        background: linear-gradient(90deg, rgba(34,197,94,0.14) 0%, rgba(15,22,41,0.5) 100%);
        border-color: rgba(34,197,94,0.28);
    }}
    .signal-banner.bearish {{
        background: linear-gradient(90deg, rgba(239,68,68,0.14) 0%, rgba(15,22,41,0.5) 100%);
        border-color: rgba(239,68,68,0.28);
    }}
    .signal-banner.mixed {{
        background: linear-gradient(90deg, rgba(245,158,11,0.12) 0%, rgba(15,22,41,0.5) 100%);
        border-color: rgba(245,158,11,0.28);
    }}
    .signal-title {{
        font-size: 1rem;
        font-weight: 700;
        margin: 0 0 0.2rem 0;
    }}
    .signal-desc {{
        font-size: 0.85rem;
        color: var(--muted);
        margin: 0;
    }}

    .pred-card {{
        background: linear-gradient(165deg, rgba(21,30,52,0.98) 0%, rgba(11,17,32,0.92) 100%);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1.35rem 1.45rem;
        height: 100%;
        position: relative;
        overflow: hidden;
    }}
    .pred-card::after {{
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, var(--accent), var(--accent2));
    }}
    .pred-card.up::after {{ background: linear-gradient(90deg, #16a34a, #22c55e); }}
    .pred-card.down::after {{ background: linear-gradient(90deg, #dc2626, #ef4444); }}

    .pred-horizon {{
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--muted);
    }}
    .pred-date {{
        font-size: 0.82rem;
        color: #64748b;
        margin: 0.15rem 0 1rem 0;
    }}
    .direction-pill {{
        display: inline-block;
        font-size: 1.05rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        padding: 0.45rem 0.85rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }}
    .direction-pill.up {{
        color: #4ade80;
        background: rgba(34,197,94,0.15);
        border: 1px solid rgba(34,197,94,0.35);
    }}
    .direction-pill.down {{
        color: #f87171;
        background: rgba(239,68,68,0.15);
        border: 1px solid rgba(239,68,68,0.35);
    }}
    .target-label {{
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--muted);
    }}
    .target-value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 2rem;
        font-weight: 700;
        margin: 0.25rem 0 0.85rem 0;
        color: #fff;
    }}
    .pred-stats {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.65rem;
    }}
    .pred-stat-box {{
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(148,163,184,0.08);
        border-radius: 10px;
        padding: 0.65rem 0.75rem;
    }}
    .pred-stat-label {{
        font-size: 0.68rem;
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.2rem;
    }}
    .pred-stat-val {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.95rem;
        font-weight: 700;
    }}
    .pred-stat-val.up {{ color: var(--up); }}
    .pred-stat-val.down {{ color: var(--down); }}

    .section-head {{
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: var(--muted);
        margin: 0 0 0.75rem 0;
        padding-left: 0.15rem;
    }}

    .sidebar-brand {{
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin-bottom: 0.15rem;
        background: linear-gradient(90deg, #60a5fa, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}
    .sidebar-tagline {{
        font-size: 0.78rem;
        color: #64748b;
        margin-bottom: 1.5rem;
    }}

    div[data-testid="stMetric"] {{
        background: var(--surface2);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 0.75rem 1rem;
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.5rem;
        background: rgba(15,22,41,0.6);
        border-radius: 12px;
        padding: 0.35rem;
        border: 1px solid var(--border);
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.85rem;
        color: var(--muted);
        padding: 0.5rem 1rem;
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, rgba(59,130,246,0.25), rgba(99,102,241,0.2)) !important;
        color: #fff !important;
    }}

    .feature-chip {{
        display: inline-block;
        background: rgba(59,130,246,0.12);
        border: 1px solid rgba(59,130,246,0.25);
        color: #93c5fd;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.3rem 0.65rem;
        border-radius: 999px;
        margin: 0.15rem 0.25rem 0.15rem 0;
    }}

    .model-stat-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.65rem 0;
        border-bottom: 1px solid rgba(148,163,184,0.08);
        font-size: 0.88rem;
    }}
    .model-stat-row:last-child {{ border-bottom: none; }}
    .model-stat-key {{ color: var(--muted); }}
    .model-stat-val {{ font-family: 'JetBrains Mono', monospace; font-weight: 600; }}

    div[data-testid="stHorizontalBlock"] div[data-testid="column"] .stButton > button {{
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.82rem;
        border: 1px solid var(--border);
        background: rgba(21,30,52,0.8);
        transition: all 0.15s;
    }}
    div[data-testid="stHorizontalBlock"] div[data-testid="column"] .stButton > button:hover {{
        border-color: rgba(59,130,246,0.5);
        color: #93c5fd;
    }}

    .market-status {{
        border-radius: 14px;
        padding: 0.85rem 1.1rem;
        margin-bottom: 1rem;
        border: 1px solid var(--border);
        display: flex;
        align-items: center;
        gap: 0.75rem;
        font-size: 0.9rem;
    }}
    .market-status.open {{
        background: rgba(34,197,94,0.1);
        border-color: rgba(34,197,94,0.28);
    }}
    .market-status.closed {{
        background: rgba(239,68,68,0.1);
        border-color: rgba(239,68,68,0.28);
    }}

    .cal-wrap {{
        background: linear-gradient(160deg, rgba(21,30,52,0.95) 0%, rgba(15,22,41,0.85) 100%);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.25rem;
        margin-bottom: 1rem;
    }}
    .cal-title {{
        font-size: 1.1rem;
        font-weight: 700;
        margin-bottom: 0.85rem;
        text-align: center;
    }}
    .cal-grid {{
        display: grid;
        grid-template-columns: repeat(7, 1fr);
        gap: 0.35rem;
    }}
    .cal-dow {{
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--muted);
        text-align: center;
        padding: 0.35rem 0;
    }}
    .cal-day {{
        aspect-ratio: 1;
        border-radius: 10px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        font-size: 0.82rem;
        font-weight: 600;
        border: 1px solid transparent;
        min-height: 44px;
    }}
    .cal-day.empty {{ visibility: hidden; }}
    .cal-day.open {{
        background: rgba(34,197,94,0.08);
        border-color: rgba(34,197,94,0.18);
        color: #bbf7d0;
    }}
    .cal-day.weekend {{
        background: rgba(100,116,139,0.15);
        border-color: rgba(100,116,139,0.25);
        color: #94a3b8;
    }}
    .cal-day.holiday {{
        background: rgba(239,68,68,0.12);
        border-color: rgba(239,68,68,0.28);
        color: #fca5a5;
    }}
    .cal-day.today {{
        box-shadow: 0 0 0 2px rgba(59,130,246,0.55);
    }}
    .cal-day .cal-reason {{
        font-size: 0.55rem;
        font-weight: 500;
        opacity: 0.85;
        margin-top: 0.1rem;
        text-align: center;
        line-height: 1.1;
        max-width: 100%;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        padding: 0 2px;
    }}
    .cal-legend {{
        display: flex;
        flex-wrap: wrap;
        gap: 1rem;
        margin-top: 1rem;
        font-size: 0.78rem;
        color: var(--muted);
    }}
    .cal-legend span {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
    }}
    .cal-legend i {{
        width: 12px; height: 12px;
        border-radius: 3px;
        display: inline-block;
    }}

    .controls-bar {{
        background: rgba(15,22,41,0.7);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 0.85rem 1rem;
        margin-bottom: 1rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data & feature engineering
# ---------------------------------------------------------------------------
def _fast_info_value(fi: object, *names: str) -> float | None:
    """Read a numeric field from yfinance fast_info."""
    for name in names:
        val = getattr(fi, name, None)
        if val is not None:
            try:
                fval = float(val)
                if fval == fval:  # exclude NaN
                    return fval
            except (TypeError, ValueError):
                continue
    return None


@st.cache_data(ttl=60, show_spinner=False)
def fetch_live_quote(ticker: str) -> LiveQuote | None:
    """
    Live quote via Yahoo Finance — aligns with TradingView / broker last price.
    Historical bars can lag or show NaN on the current incomplete session.
    """
    try:
        fi = yf.Ticker(ticker).fast_info
        current = _fast_info_value(fi, "last_price", "regular_market_price")
        previous = _fast_info_value(fi, "previous_close", "regular_market_previous_close")
        if current is None or previous is None:
            return None
        vol_raw = _fast_info_value(fi, "last_volume", "regular_market_volume")
        volume = int(vol_raw) if vol_raw is not None else None
        currency = str(getattr(fi, "currency", "USD") or "USD")
        return LiveQuote(current, previous, volume, currency)
    except Exception:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_stock_history(ticker: str, years: int = HISTORY_YEARS) -> pd.DataFrame:
    """Download daily OHLCV — unadjusted prices, completed sessions only."""
    end = datetime.now(ET) + timedelta(days=1)
    start = end - timedelta(days=years * 365)
    raw = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        progress=False,
        auto_adjust=False,
    )
    if raw.empty:
        return raw

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df.columns = ["open", "high", "low", "close", "volume"]
    # Drop incomplete sessions (e.g. today with NaN close but partial volume)
    return df.dropna(subset=["close", "open", "high", "low"])


def resolve_display_prices(
    history: pd.DataFrame,
    quote: LiveQuote | None,
) -> tuple[float, float, int, str]:
    """
    Return (current_price, previous_close, volume, price_label) for KPI cards.
    Prefers live quote; falls back to last completed historical bar.
    """
    if quote is not None:
        vol = quote.volume if quote.volume is not None else int(history["volume"].iloc[-1])
        return quote.current_price, quote.previous_close, vol, "Live Price"

    current = float(history["close"].iloc[-1])
    prev = float(history["close"].iloc[-2]) if len(history) > 1 else current
    return current, prev, int(history["volume"].iloc[-1]), "Last Close"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build lag, moving-average, and volatility features for regression."""
    out = df.copy()
    out["lag_1"] = out["close"].shift(1)
    out["lag_2"] = out["close"].shift(2)
    out["lag_3"] = out["close"].shift(3)
    out["ma_5"] = out["close"].rolling(window=5).mean()
    out["volatility"] = out["close"].pct_change().rolling(window=5).std()
    return out


def calendar_today() -> date:
    """Current calendar date in US Eastern Time."""
    return datetime.now(ET).date()


def next_trading_session_after(day: date) -> date:
    """First open session strictly after `day`."""
    return resolve_to_trading_day(day + timedelta(days=1))


def next_forecast_session(last_session: pd.Timestamp) -> date:
    """
    Earliest forecast date: next open session on or after calendar today.
    Fixes weekend gaps where the last data bar is Friday but today is Saturday.
    """
    today = calendar_today()
    last = pd.Timestamp(last_session).date()
    start_from = today if today > last else next_trading_session_after(last)
    return resolve_to_trading_day(start_from)


def next_trading_dates(from_date: pd.Timestamp, n_days: int = 2) -> list[pd.Timestamp]:
    """Return the next `n_days` market-open sessions after the last known close."""
    dates: list[pd.Timestamp] = []
    cursor = next_forecast_session(from_date)
    for _ in range(n_days):
        dates.append(pd.Timestamp(cursor))
        cursor = next_trading_session_after(cursor)
    return dates


def compute_market_stats(df: pd.DataFrame, months: int) -> dict:
    """Derive supplementary KPIs for the dashboard header."""
    cutoff = df.index.max() - pd.DateOffset(months=months)
    window = df.loc[df.index >= cutoff]
    featured = engineer_features(df)

    period_high = float(window["close"].max())
    period_low = float(window["close"].min())
    avg_volume = int(window["volume"].mean())
    current_vol = float(featured["volatility"].iloc[-1]) if not featured["volatility"].isna().iloc[-1] else 0.0
    ma5 = float(featured["ma_5"].iloc[-1]) if not featured["ma_5"].isna().iloc[-1] else float(df["close"].iloc[-1])

    if len(window) > 1:
        period_chg = (window["close"].iloc[-1] / window["close"].iloc[0] - 1) * 100
    else:
        period_chg = 0.0

    return {
        "period_high": period_high,
        "period_low": period_low,
        "avg_volume": avg_volume,
        "volatility": current_vol,
        "ma5": ma5,
        "period_chg": period_chg,
    }


# ---------------------------------------------------------------------------
# US market calendar (NYSE — weekends + observed holidays)
# ---------------------------------------------------------------------------
class NYSECalendar(AbstractHolidayCalendar):
    """NYSE full-day closures (standard US equity market holidays)."""

    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=nearest_workday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


@st.cache_data(show_spinner=False)
def get_nyse_holidays(start: str, end: str) -> pd.DatetimeIndex:
    """Cached NYSE holiday dates for a range."""
    return NYSECalendar().holidays(start=start, end=end)


def get_holiday_lookup(year: int) -> dict[date, str]:
    """Map each closed holiday date in `year` to its name."""
    start = f"{year - 1}-01-01"
    end = f"{year + 1}-12-31"
    holidays = get_nyse_holidays(start, end)
    lookup: dict[date, str] = {}
    for ts in holidays:
        lookup[ts.date()] = _holiday_label(ts)
    return lookup


def _holiday_label(ts: pd.Timestamp) -> str:
    """Best-effort short label for a NYSE holiday date."""
    month_day = (ts.month, ts.day)
    labels = {
        (1, 1): "New Year",
        (7, 4): "July 4th",
        (6, 19): "Juneteenth",
        (12, 25): "Christmas",
    }
    if month_day in labels:
        return labels[month_day]
    if ts.month == 1 and ts.dayofweek == 0:
        return "MLK Day"
    if ts.month == 2 and ts.dayofweek == 0:
        return "Presidents"
    if ts.month == 5 and ts.dayofweek == 0:
        return "Memorial"
    if ts.month == 9 and ts.dayofweek == 0:
        return "Labor Day"
    if ts.month == 11 and ts.dayofweek == 3:
        return "Thanksgiving"
    if ts.month == 4 or ts.month == 3:
        return "Good Friday"
    return "Holiday"


def get_closure_reason(day: date, holiday_lookup: dict[date, str] | None = None) -> str | None:
    """Return why the market is closed, or None if it is open."""
    if day.weekday() >= 5:
        return "Weekend"
    if holiday_lookup is None:
        holiday_lookup = get_holiday_lookup(day.year)
    return holiday_lookup.get(day)


def is_market_open(day: date, holiday_lookup: dict[date, str] | None = None) -> bool:
    return get_closure_reason(day, holiday_lookup) is None


def resolve_to_trading_day(day: date, holiday_lookup: dict[date, str] | None = None) -> date:
    """Snap forward to the next open US equity session."""
    if holiday_lookup is None:
        holiday_lookup = get_holiday_lookup(day.year)
    cursor = day
    for _ in range(366):
        if is_market_open(cursor, holiday_lookup):
            return cursor
        cursor += timedelta(days=1)
        if cursor.year != day.year:
            holiday_lookup = get_holiday_lookup(cursor.year)
    return day


def next_trading_day_after(from_date: pd.Timestamp | date) -> date:
    """First open session strictly after `from_date` (legacy alias)."""
    return next_trading_session_after(pd.Timestamp(from_date).date())


def business_days_between(from_date: pd.Timestamp | date, to_date: date) -> int:
    """Count trading sessions from `from_date` (exclusive) through `to_date` (inclusive)."""
    start = pd.Timestamp(from_date).date()
    end = resolve_to_trading_day(to_date)
    if end <= start:
        return 0

    count = 0
    cursor = start
    while cursor < end:
        cursor += timedelta(days=1)
        if is_market_open(cursor, get_holiday_lookup(cursor.year)):
            count += 1
    return count


def get_market_status_today() -> tuple[str, str, str]:
    """Return (status_key, title, description) including live session hours (ET)."""
    now_et = datetime.now(ET)
    today = now_et.date()
    reason = get_closure_reason(today)

    if reason:
        nxt = resolve_to_trading_day(today + timedelta(days=1))
        next_label = f"Next session: {nxt.strftime('%A, %b %d')} ({SESSION_HOURS_LABEL})."
        if reason == "Weekend":
            return "closed", "Market Closed — Weekend", next_label
        return "closed", f"Market Closed — {reason}", next_label

    open_dt = now_et.replace(hour=MARKET_OPEN_HOUR, minute=MARKET_OPEN_MIN, second=0, microsecond=0)
    close_dt = now_et.replace(hour=MARKET_CLOSE_HOUR, minute=MARKET_CLOSE_MIN, second=0, microsecond=0)

    if now_et < open_dt:
        mins_to_open = int((open_dt - now_et).total_seconds() // 60)
        hrs, mins = divmod(mins_to_open, 60)
        return (
            "closed",
            "Pre-Market",
            f"Opens in {hrs}h {mins}m (9:30 AM ET) · Regular session {SESSION_HOURS_LABEL}.",
        )

    if now_et >= close_dt:
        nxt = resolve_to_trading_day(today + timedelta(days=1))
        return (
            "closed",
            "After Hours",
            f"Closed at 4:00 PM ET · Regular session {SESSION_HOURS_LABEL}. "
            f"Next session: {nxt.strftime('%A, %b %d')}.",
        )

    mins_left = int((close_dt - now_et).total_seconds() // 60)
    hrs, mins = divmod(mins_left, 60)
    return (
        "open",
        "Market Open",
        f"Regular session {SESSION_HOURS_LABEL} · Closes in {hrs}h {mins}m (4:00 PM ET).",
    )


# ---------------------------------------------------------------------------
# Session state — single source of truth for ticker & forecast date
# ---------------------------------------------------------------------------
def init_app_state() -> None:
    """Initialize persisted UI state once per browser session."""
    st.session_state.setdefault("ticker", "AAPL")
    st.session_state.setdefault("chart_months", CHART_MONTHS_DEFAULT)
    st.session_state.setdefault("show_volume", True)
    st.session_state.setdefault("show_forecast", True)
    st.session_state.setdefault("chart_drag_mode", "pan")
    st.session_state.setdefault("forecast_date", None)
    st.session_state.setdefault("_loaded_ticker", None)
    st.session_state.setdefault("_reset_forecast_on_load", False)
    st.session_state.setdefault("sidebar_custom_symbol", st.session_state.get("ticker", "AAPL"))


def _as_date(value: date | datetime | None) -> date | None:
    if value is None:
        return None
    return value.date() if isinstance(value, datetime) else value


def get_ticker() -> str:
    """Read normalized ticker without writing session state."""
    return str(st.session_state.get("ticker", "AAPL")).strip().upper()


def normalize_ticker_state() -> None:
    """Uppercase ticker — call only before the ticker widget is rendered."""
    clean = get_ticker()
    if st.session_state.ticker != clean:
        st.session_state.ticker = clean


def sync_forecast_date(latest_date: pd.Timestamp) -> tuple[date, date]:
    """
    Keep forecast_date within valid bounds.
    Resets to next session only after a confirmed ticker switch (not while typing).
    Must run before the forecast_date widget is rendered.
    """
    min_forecast = next_forecast_session(latest_date)
    max_forecast = pd.Timestamp(
        pd.Timestamp(latest_date) + BDay(MAX_FORECAST_BDAYS)
    ).date()
    ticker = get_ticker()

    if st.session_state.get("_reset_forecast_on_load") or st.session_state.get("_loaded_ticker") != ticker:
        st.session_state.forecast_date = min_forecast
        st.session_state._reset_forecast_on_load = False
        st.session_state._loaded_ticker = ticker
    elif st.session_state.forecast_date is None:
        st.session_state.forecast_date = min_forecast
    else:
        current = _as_date(st.session_state.forecast_date)
        if current is not None:
            if current < min_forecast:
                st.session_state.forecast_date = min_forecast
            elif current > max_forecast:
                st.session_state.forecast_date = max_forecast

    return min_forecast, max_forecast


def set_ticker(new_ticker: str) -> None:
    """Update ticker; forecast date resets after the new symbol loads."""
    new_ticker = new_ticker.strip().upper()
    if new_ticker and new_ticker != get_ticker():
        st.session_state.ticker = new_ticker
        st.session_state._reset_forecast_on_load = True


def build_month_calendar_html(year: int, month: int) -> str:
    """Render a visual month grid highlighting open, weekend, and holiday days."""
    holiday_lookup = get_holiday_lookup(year)
    today = calendar_today()
    month_name = calendar.month_name[month]
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    header = "".join(f'<div class="cal-dow">{d}</div>' for d in dow_labels)
    cells: list[str] = []

    for week in calendar.monthcalendar(year, month):
        for i, day_num in enumerate(week):
            if day_num == 0:
                cells.append('<div class="cal-day empty"></div>')
                continue

            day = date(year, month, day_num)
            reason = get_closure_reason(day, holiday_lookup)
            classes = ["cal-day"]
            if day == today:
                classes.append("today")

            if reason == "Weekend":
                classes.append("weekend")
                reason_html = '<span class="cal-reason">Weekend</span>'
            elif reason:
                classes.append("holiday")
                reason_html = f'<span class="cal-reason">{reason}</span>'
            else:
                classes.append("open")
                reason_html = f'<span class="cal-reason">{SESSION_HOURS_LABEL}</span>'

            cells.append(
                f'<div class="{" ".join(classes)}" title="{day.strftime("%Y-%m-%d")}">'
                f'{day_num}{reason_html}</div>'
            )

    legend = """
    <div class="cal-legend">
        <span><i style="background:rgba(34,197,94,0.5)"></i> Open</span>
        <span><i style="background:rgba(100,116,139,0.5)"></i> Weekend</span>
        <span><i style="background:rgba(239,68,68,0.5)"></i> Holiday</span>
        <span><i style="border:2px solid rgba(59,130,246,0.7);background:transparent"></i> Today</span>
    </div>
    """

    return f"""
    <div class="cal-wrap">
        <div class="cal-title">{month_name} {year}</div>
        <div class="cal-grid">{header}{"".join(cells)}</div>
        {legend}
    </div>
    """


def list_upcoming_closures(from_day: date, count: int = 8) -> list[tuple[date, str]]:
    """Next N market closure dates with reasons."""
    closures: list[tuple[date, str]] = []
    cursor = from_day
    while len(closures) < count:
        reason = get_closure_reason(cursor)
        if reason:
            closures.append((cursor, reason))
        cursor += timedelta(days=1)
    return closures


# ---------------------------------------------------------------------------
# Machine learning
# ---------------------------------------------------------------------------
def train_and_predict(
    df: pd.DataFrame,
    horizon: int,
) -> tuple[float | None, LinearRegression | None, float | None]:
    """
    Train a Linear Regression model for a given forecast horizon (business days).
    Returns (predicted_price, fitted_model, r2_score).
    """
    if horizon < 1 or horizon > MAX_FORECAST_BDAYS:
        return None, None, None

    featured = engineer_features(df)
    featured[f"target_{horizon}d"] = featured["close"].shift(-horizon)

    train_df = featured.dropna(subset=FEATURE_COLS + [f"target_{horizon}d"])
    if len(train_df) < 30:
        return None, None, None

    X = train_df[FEATURE_COLS].values
    y = train_df[f"target_{horizon}d"].values

    model = LinearRegression()
    model.fit(X, y)
    r2 = float(model.score(X, y))

    latest_features = featured[FEATURE_COLS].iloc[[-1]]
    if latest_features.isna().any(axis=None):
        return None, model, r2

    prediction = float(model.predict(latest_features.values)[0])
    return prediction, model, r2


def predict_for_date(
    df: pd.DataFrame,
    last_session: pd.Timestamp,
    target_day: date,
) -> tuple[date, int, float | None, LinearRegression | None, float | None]:
    """
    Resolve a calendar date to a trading session and return the ML forecast.
    Returns (resolved_date, horizon_bdays, price, model, r2).
    """
    resolved = resolve_to_trading_day(target_day)
    horizon = business_days_between(last_session, resolved)
    if horizon < 1:
        return resolved, 0, None, None, None
    price, model, r2 = train_and_predict(df, horizon)
    return resolved, horizon, price, model, r2


def format_direction(current: float, predicted: float) -> tuple[str, str, float, float]:
    """Return direction label, tone key, dollar change, and percent change."""
    delta = predicted - current
    pct = (delta / current) * 100 if current else 0.0
    if predicted >= current:
        return "HIGH (UP)", "up", delta, pct
    return "LOW (DOWN)", "down", delta, pct


def consensus_signal(pred_1d: float | None, pred_2d: float | None, current: float) -> tuple[str, str, str]:
    """Build an aggregate signal label from both horizon predictions."""
    if pred_1d is None or pred_2d is None:
        return "Awaiting Data", "mixed", "Insufficient history to compute a consensus signal."

    up_count = sum(p >= current for p in (pred_1d, pred_2d))
    if up_count == 2:
        return "Bullish Consensus", "bullish", "Both models forecast higher closes over the next two sessions."
    if up_count == 0:
        return "Bearish Consensus", "bearish", "Both models forecast lower closes over the next two sessions."
    return "Mixed Signals", "mixed", "Horizons disagree — short-term direction is uncertain."


# ---------------------------------------------------------------------------
# UI components
# ---------------------------------------------------------------------------
def render_hero() -> None:
    status_key, status_title, status_desc = get_market_status_today()
    badge_class = "live-badge" if status_key == "open" else "live-badge"
    dot_style = "" if status_key == "open" else 'style="background:#ef4444;box-shadow:0 0 8px #ef4444;"'
    badge_label = "Market Open" if status_key == "open" else "Market Closed"

    st.markdown(
        f"""
        <div class="hero">
            <div class="{badge_class}"><span class="live-dot" {dot_style}></span> {badge_label}</div>
            <p class="hero-title">PredictStock AI</p>
            <p class="hero-sub">
                Machine-learning price forecasts powered by Linear Regression, engineered
                with lag features, moving averages, and volatility — updated from live
                Yahoo Finance data.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_market_status_banner() -> None:
    status_key, status_title, status_desc = get_market_status_today()
    st.markdown(
        f"""
        <div class="market-status {status_key}">
            <span style="font-size:1.35rem;">{"🟢" if status_key == "open" else "🔴"}</span>
            <div>
                <strong>{status_title}</strong><br>
                <span style="color:#94a3b8;font-size:0.85rem;">{status_desc}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_main_controls(latest_date: pd.Timestamp) -> None:
    """Main-area control bar — state persists via session_state keys."""
    normalize_ticker_state()
    min_forecast, max_forecast = sync_forecast_date(latest_date)

    st.markdown('<div class="controls-bar">', unsafe_allow_html=True)
    st.caption("Quick controls — use the **›** button top-left to reopen the sidebar anytime.")

    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.2])

    with c1:
        st.text_input("Ticker", key="ticker", max_chars=12)
    with c2:
        st.selectbox("Chart", [3, 4, 5, 6], key="chart_months")
    with c3:
        st.toggle("Volume", key="show_volume")
        st.toggle("Forecast line", key="show_forecast")
    with c4:
        st.date_input(
            "Forecast date",
            min_value=min_forecast,
            max_value=max_forecast,
            help="Pick any future date — weekends & holidays auto-adjust to the next open session.",
            key="forecast_date",
        )

    st.markdown("</div>", unsafe_allow_html=True)


def render_signal_banner(title: str, tone: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="signal-banner {tone}">
            <div>
                <p class="signal-title">{title}</p>
                <p class="signal-desc">{description}</p>
            </div>
            <div style="font-size:1.75rem;">{"🟢" if tone == "bullish" else "🔴" if tone == "bearish" else "🟡"}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_card(
    horizon_label: str,
    target_date: pd.Timestamp,
    current_price: float,
    predicted_price: float | None,
    r2: float | None,
) -> None:
    """Render a premium prediction card for one forecast horizon."""
    if predicted_price is None:
        st.markdown(
            f"""
            <div class="pred-card">
                <div class="pred-horizon">{horizon_label}</div>
                <div class="pred-date">{target_date.strftime("%A, %b %d, %Y")}</div>
                <p style="color:#94a3b8;margin:1rem 0;">Not enough data to generate a prediction.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    direction, tone, delta, pct = format_direction(current_price, predicted_price)
    sign = "+" if delta >= 0 else ""
    r2_display = f"{r2:.1%}" if r2 is not None else "N/A"

    st.markdown(
        f"""
        <div class="pred-card {tone}">
            <div class="pred-horizon">{horizon_label}</div>
            <div class="pred-date">{target_date.strftime("%A, %b %d, %Y")}</div>
            <div class="direction-pill {tone}">{direction}</div>
            <div class="target-label">Price Target</div>
            <div class="target-value">${predicted_price:,.2f}</div>
            <div class="pred-stats">
                <div class="pred-stat-box">
                    <div class="pred-stat-label">Dollar Change</div>
                    <div class="pred-stat-val {tone}">{sign}${delta:,.2f}</div>
                </div>
                <div class="pred-stat-box">
                    <div class="pred-stat-label">Percent Shift</div>
                    <div class="pred-stat-val {tone}">{sign}{pct:.2f}%</div>
                </div>
                <div class="pred-stat-box">
                    <div class="pred-stat-label">From Current</div>
                    <div class="pred-stat-val">${current_price:,.2f}</div>
                </div>
                <div class="pred-stat-box">
                    <div class="pred-stat-label">Model R²</div>
                    <div class="pred-stat-val">{r2_display}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_price_chart(
    df: pd.DataFrame,
    months: int,
    pred_1d: float | None,
    pred_2d: float | None,
    trading_dates: list[pd.Timestamp],
    show_volume: bool = True,
    custom_forecast: tuple[pd.Timestamp, float] | None = None,
    drag_mode: str = "pan",
    live_price: float | None = None,
) -> go.Figure:
    """Professional candlestick chart with MA overlay, volume, and forecast markers."""
    cutoff = df.index.max() - pd.DateOffset(months=months)
    chart_df = df.loc[df.index >= cutoff].copy()
    ma5 = chart_df["close"].rolling(window=5).mean()

    fig = make_subplots(
        rows=2 if show_volume else 1,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.75, 0.25] if show_volume else [1.0],
    )

    fig.add_trace(
        go.Candlestick(
            x=chart_df.index,
            open=chart_df["open"],
            high=chart_df["high"],
            low=chart_df["low"],
            close=chart_df["close"],
            name="Price",
            increasing=dict(line=dict(color="#22c55e", width=1), fillcolor="#22c55e"),
            decreasing=dict(line=dict(color="#ef4444", width=1), fillcolor="#ef4444"),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=chart_df.index,
            y=ma5,
            mode="lines",
            name="5-Day MA",
            line=dict(color="#fbbf24", width=1.5),
            hovertemplate="MA5: $%{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    last_date = chart_df.index[-1]
    last_close = float(chart_df["close"].iloc[-1])

    if live_price is not None and abs(live_price - last_close) > 0.009:
        fig.add_trace(
            go.Scatter(
                x=[chart_df.index[0], chart_df.index[-1]],
                y=[live_price, live_price],
                mode="lines",
                name="Live Price",
                line=dict(color="#38bdf8", width=1.5, dash="dashdot"),
                hovertemplate=f"Live: ${live_price:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if pred_1d is not None and pred_2d is not None and len(trading_dates) >= 2:
        anchor_price = live_price if live_price is not None else last_close
        forecast_x = [last_date, trading_dates[0], trading_dates[1]]
        forecast_y = [anchor_price, pred_1d, pred_2d]
        if custom_forecast:
            custom_ts, custom_price = custom_forecast
            if custom_ts not in forecast_x:
                forecast_x.append(custom_ts)
                forecast_y.append(custom_price)
        fig.add_trace(
            go.Scatter(
                x=forecast_x,
                y=forecast_y,
                mode="lines+markers",
                name="ML Forecast",
                line=dict(color="#38bdf8", width=2, dash="dot"),
                marker=dict(size=9, color="#38bdf8", symbol="diamond"),
                hovertemplate="Forecast: $%{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
    elif custom_forecast:
        custom_ts, custom_price = custom_forecast
        anchor_price = live_price if live_price is not None else last_close
        fig.add_trace(
            go.Scatter(
                x=[last_date, custom_ts],
                y=[anchor_price, custom_price],
                mode="lines+markers",
                name="Custom Forecast",
                line=dict(color="#f59e0b", width=2, dash="dot"),
                marker=dict(size=[7, 11], color="#f59e0b", symbol="diamond"),
                hovertemplate="Forecast: $%{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if show_volume:
        vol_colors = [
            "#22c55e" if chart_df["close"].iloc[i] >= chart_df["open"].iloc[i] else "#ef4444"
            for i in range(len(chart_df))
        ]
        fig.add_trace(
            go.Bar(
                x=chart_df.index,
                y=chart_df["volume"],
                name="Volume",
                marker=dict(color=vol_colors, opacity=0.55),
                hovertemplate="Vol: %{y:,.0f}<extra></extra>",
            ),
            row=2,
            col=1,
        )

    layout = dict(
        height=560 if show_volume else 460,
        margin=dict(l=4, r=4, t=36, b=4),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,22,41,0.55)",
        font=dict(family="Inter, sans-serif", color="#94a3b8", size=11),
        dragmode=drag_mode,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="x unified",
        xaxis=dict(showgrid=False, zeroline=False, rangeslider=dict(visible=False)),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(148,163,184,0.1)",
            zeroline=False,
            tickformat="$,.2f",
            title="Price (USD)",
            side="right",
        ),
    )
    if show_volume:
        layout["xaxis2"] = dict(showgrid=False, zeroline=False, matches="x")
        layout["yaxis2"] = dict(
            showgrid=False,
            zeroline=False,
            title="Volume",
            side="right",
        )

    fig.update_layout(**layout)
    fig.update_traces(xaxis="x", selector=dict(type="candlestick"))
    return fig


FEATURE_DESCRIPTIONS = {
    "lag_1": ("Yesterday's Close", "Where the stock finished the previous trading day."),
    "lag_2": ("2 Days Ago Close", "Closing price from two sessions back — captures short momentum."),
    "lag_3": ("3 Days Ago Close", "Closing price from three sessions back — adds trend context."),
    "ma_5": ("5-Day Average", "Smooths recent noise; shows the short-term price trend."),
    "volatility": ("5-Day Volatility", "How wildly the price has swung lately — higher = more unstable."),
}


def _explain_r2(r2: float | None) -> str:
    if r2 is None:
        return "Not available"
    if r2 >= 0.7:
        return f"{r2:.0%} — Strong fit on past data"
    if r2 >= 0.4:
        return f"{r2:.0%} — Moderate fit; use as a guide only"
    return f"{r2:.0%} — Weak fit; treat predictions cautiously"


def render_model_insights(
    history: pd.DataFrame,
    model_1d: LinearRegression | None,
    model_2d: LinearRegression | None,
    r2_1d: float | None = None,
    r2_2d: float | None = None,
) -> None:
    """Plain-language explanation of how the model works."""
    featured = engineer_features(history)
    featured["target_1d"] = featured["close"].shift(-1)
    train_rows = len(featured.dropna(subset=FEATURE_COLS + ["target_1d"]))

    st.markdown("### How predictions are made")
    st.markdown(
        """
        The app trains a **Linear Regression** model on ~3 years of daily prices.
        It learns patterns from recent price history, then projects the **next closing price**
        for the date you pick. Think of it as a statistical trend line — not a crystal ball.
        """
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Training days", f"{train_rows:,}")
    c2.metric("Tomorrow model fit", _explain_r2(r2_1d).split(" — ")[0] if r2_1d else "N/A")
    c3.metric("2-day model fit", _explain_r2(r2_2d).split(" — ")[0] if r2_2d else "N/A")

    st.markdown("#### What the model looks at")
    for col in FEATURE_COLS:
        title, desc = FEATURE_DESCRIPTIONS[col]
        st.markdown(f"- **{title}** — {desc}")

    if model_1d is not None:
        st.markdown("#### What influences tomorrow's prediction most")
        st.caption("Positive weight → higher feature value pushes prediction up. Negative → pushes it down.")

        coef_df = pd.DataFrame({
            "Signal": [FEATURE_DESCRIPTIONS[c][0] for c in FEATURE_COLS],
            "Influence ($ per unit)": model_1d.coef_,
        }).sort_values("Influence ($ per unit)", key=abs, ascending=True)

        fig = go.Figure(go.Bar(
            x=coef_df["Influence ($ per unit)"],
            y=coef_df["Signal"],
            orientation="h",
            marker=dict(
                color=[
                    "#22c55e" if v >= 0 else "#ef4444"
                    for v in coef_df["Influence ($ per unit)"]
                ],
            ),
            hovertemplate="Influence: %{x:+.4f}<extra></extra>",
        ))
        fig.update_layout(
            height=280,
            margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8"),
            xaxis_title="Impact on predicted price",
            yaxis_title="",
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        st.markdown(f"**Tomorrow model accuracy on past data:** {_explain_r2(r2_1d)}")
        if r2_2d is not None:
            st.markdown(f"**2-day model accuracy on past data:** {_explain_r2(r2_2d)}")

    with st.expander("Technical details"):
        st.markdown(
            f"""
            | Setting | Value |
            |---------|-------|
            | Algorithm | scikit-learn Linear Regression |
            | Data source | Yahoo Finance (yfinance) |
            | History used | ~{HISTORY_YEARS} years of daily OHLCV |
            | Forecast range | Up to {MAX_FORECAST_BDAYS} trading sessions (~12 weeks) |
            | Trading calendar | NYSE holidays + weekends excluded |
            """
        )

    st.warning(
        "⚠️ **Disclaimer:** For educational purposes only. Not financial advice. "
        "Markets are influenced by news, earnings, and events no model can predict."
    )


def render_ticker_header(ticker: str, latest_date: pd.Timestamp, company: str) -> None:
    today = calendar_today()
    st.markdown(
        f"""
        <div style="display:flex;align-items:flex-end;justify-content:space-between;margin-bottom:1rem;flex-wrap:wrap;gap:0.75rem;">
            <div>
                <div style="font-size:2.4rem;font-weight:800;letter-spacing:-0.03em;line-height:1;">
                    {ticker}
                    <span style="font-size:1rem;font-weight:500;color:#64748b;margin-left:0.5rem;">{company}</span>
                </div>
            </div>
            <div style="text-align:right;color:#64748b;font-size:0.85rem;">
                Today: <strong style="color:#e2e8f0;">{today.strftime("%A, %b %d, %Y")}</strong><br>
                Last close: <strong style="color:#e2e8f0;font-size:1rem;">{latest_date.strftime("%A, %b %d, %Y")}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar() -> None:
    st.sidebar.markdown('<p class="sidebar-brand">PredictStock</p>', unsafe_allow_html=True)
    st.sidebar.markdown('<p class="sidebar-tagline">AI-powered multi-stock forecasts</p>', unsafe_allow_html=True)

    st.sidebar.markdown("**Quick Watchlist**")
    chip_cols = st.sidebar.columns(4)
    for i, sym in enumerate(POPULAR_TICKERS):
        with chip_cols[i % 4]:
            if st.button(sym, key=f"chip_{sym}", use_container_width=True):
                set_ticker(sym)
                st.rerun()

    st.sidebar.divider()

    selection_mode = st.sidebar.radio(
        "Ticker source",
        ["Watchlist", "Custom symbol"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if selection_mode == "Watchlist":
        idx = (
            POPULAR_TICKERS.index(get_ticker())
            if get_ticker() in POPULAR_TICKERS
            else 0
        )
        picked = st.sidebar.selectbox("Select stock", POPULAR_TICKERS, index=idx)
        if picked != get_ticker():
            set_ticker(picked)
            st.rerun()
    else:
        st.sidebar.text_input("Symbol", key="sidebar_custom_symbol")
        if st.sidebar.button("Load symbol", use_container_width=True):
            sym = st.session_state.get("sidebar_custom_symbol", "").strip().upper()
            if sym:
                set_ticker(sym)
                st.rerun()

    st.sidebar.divider()
    st.sidebar.markdown("**Display**")
    st.sidebar.caption("Chart, volume & forecast toggles are in the Quick controls bar.")

    if st.sidebar.button("↻ Refresh data", use_container_width=True, type="primary"):
        fetch_stock_history.clear()
        fetch_live_quote.clear()
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.caption("Models retrain on every ticker change. Cache TTL: 5 min.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    init_app_state()
    normalize_ticker_state()
    render_hero()
    render_sidebar()

    ticker = get_ticker()
    if not ticker:
        st.info("Select or enter a ticker symbol to begin.")
        st.stop()

    fetched_ticker = ticker

    with st.spinner(f"Fetching {ticker} data & training models…"):
        history = fetch_stock_history(ticker)
        live_quote = fetch_live_quote(ticker)

    if history.empty or len(history) < 30:
        st.error(f"Could not load sufficient history for **{ticker}**. Check the symbol and retry.")
        st.stop()

    latest_date = history.index[-1]
    render_market_status_banner()
    render_main_controls(latest_date)

    ticker = get_ticker()
    if ticker != fetched_ticker:
        with st.spinner(f"Switching to {ticker}…"):
            history = fetch_stock_history(ticker)
            live_quote = fetch_live_quote(ticker)
        if history.empty or len(history) < 30:
            st.error(f"Could not load sufficient history for **{ticker}**.")
            st.stop()
        st.session_state._reset_forecast_on_load = True
        st.rerun()

    chart_months = st.session_state.chart_months
    show_volume = st.session_state.show_volume
    show_forecast = st.session_state.show_forecast
    picked_date = _as_date(st.session_state.forecast_date) or next_forecast_session(latest_date)

    company = TICKER_LABELS.get(ticker, "Custom Symbol")
    current_close, prev_close, latest_volume, price_label = resolve_display_prices(history, live_quote)
    close_delta = current_close - prev_close
    close_delta_pct = (close_delta / prev_close * 100) if prev_close else 0.0
    delta_tone = "up" if close_delta > 0 else "down" if close_delta < 0 else "neutral"
    ml_anchor_close = float(history["close"].iloc[-1])

    pred_1d, model_1d, r2_1d = train_and_predict(history, horizon=1)
    pred_2d, model_2d, r2_2d = train_and_predict(history, horizon=2)
    trading_dates = next_trading_dates(latest_date, n_days=2)

    resolved_date, custom_horizon, pred_custom, model_custom, r2_custom = predict_for_date(
        history, latest_date, picked_date
    )
    custom_ts = pd.Timestamp(resolved_date)
    stats = compute_market_stats(history, chart_months)

    signal_title, signal_tone, signal_desc = consensus_signal(pred_1d, pred_2d, current_close)

    render_ticker_header(ticker, latest_date, company)
    render_signal_banner(signal_title, signal_tone, signal_desc)

    if live_quote is not None:
        st.caption(
            f"Prices from **live Yahoo Finance quote** ({live_quote.currency}) — "
            f"last completed session close was ${ml_anchor_close:,.2f} on "
            f"{latest_date.strftime('%b %d, %Y')}."
        )
    else:
        st.caption("Live quote unavailable — showing last completed session close from historical data.")

    # KPI row
    st.markdown(
        f"""
        <div class="kpi-grid">
            {''.join([
                f'<div class="kpi-card"><div class="kpi-label">{price_label}</div>'
                f'<div class="kpi-value">${current_close:,.2f}</div>'
                f'<div class="kpi-delta {delta_tone}">{close_delta:+.2f} ({close_delta_pct:+.2f}%)</div></div>',
                f'<div class="kpi-card"><div class="kpi-label">Previous Close</div>'
                f'<div class="kpi-value">${prev_close:,.2f}</div></div>',
                f'<div class="kpi-card"><div class="kpi-label">Volume</div>'
                f'<div class="kpi-value">{latest_volume:,}</div>'
                f'<div class="kpi-delta neutral">Avg {stats["avg_volume"]:,}</div></div>',
                f'<div class="kpi-card"><div class="kpi-label">{chart_months}M Range</div>'
                f'<div class="kpi-value">${stats["period_low"]:,.0f} – ${stats["period_high"]:,.0f}</div>'
                f'<div class="kpi-delta {"up" if stats["period_chg"] >= 0 else "down"}">{stats["period_chg"]:+.1f}% period</div></div>',
            ])}
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_overview, tab_calendar, tab_chart, tab_model = st.tabs(
        ["Overview", "Market Calendar", "Price Chart", "Model Insights"]
    )

    with tab_overview:
        st.markdown('<p class="section-head">Your Custom Forecast</p>', unsafe_allow_html=True)

        if picked_date != resolved_date:
            st.info(
                f"**{picked_date.strftime('%A, %b %d, %Y')}** is a market closure "
                f"({get_closure_reason(picked_date)}). Forecast adjusted to the next open session: "
                f"**{resolved_date.strftime('%A, %b %d, %Y')}**."
            )

        weeks_out = custom_horizon / 5
        horizon_label = (
            f"Custom · +{custom_horizon} sessions (~{weeks_out:.1f} wks)"
            if custom_horizon > 2
            else f"Custom · +{custom_horizon} session{'s' if custom_horizon != 1 else ''}"
        )
        render_prediction_card(
            horizon_label,
            custom_ts,
            current_close,
            pred_custom,
            r2_custom,
        )

        if custom_horizon > 10:
            st.warning(
                "Forecasts beyond ~2 weeks rely on increasingly distant targets and become "
                "less reliable. Treat long-range predictions as directional estimates only."
            )

        st.markdown('<p class="section-head" style="margin-top:1.5rem;">Quick Forecasts</p>', unsafe_allow_html=True)
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            render_prediction_card("Tomorrow · +1 Session", trading_dates[0], current_close, pred_1d, r2_1d)
        with c2:
            render_prediction_card("2-Days Out · +2 Sessions", trading_dates[1], current_close, pred_2d, r2_2d)

        st.markdown('<p class="section-head" style="margin-top:1.5rem;">Secondary Metrics</p>', unsafe_allow_html=True)
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("5-Day MA", f"${stats['ma5']:,.2f}")
        s2.metric("Daily Volatility", f"{stats['volatility']:.2%}")
        s3.metric(f"{chart_months}M High", f"${stats['period_high']:,.2f}")
        s4.metric(f"{chart_months}M Low", f"${stats['period_low']:,.2f}")

    with tab_calendar:
        st.markdown('<p class="section-head">NYSE / NASDAQ Schedule</p>', unsafe_allow_html=True)
        st.caption(
            "Green = regular session · Gray = weekend · Red = full-day market holiday "
            "(New Year, MLK, Presidents, Good Friday, Memorial, Juneteenth, July 4th, "
            "Labor, Thanksgiving, Christmas)."
        )

        today = calendar_today()
        nav1, nav2, nav3 = st.columns([1, 2, 1])
        with nav2:
            cal_col1, cal_col2 = st.columns(2)
            with cal_col1:
                cal_month = st.selectbox(
                    "Month",
                    list(range(1, 13)),
                    format_func=lambda m: calendar.month_name[m],
                    index=today.month - 1,
                    key="cal_month",
                )
            with cal_col2:
                cal_year = st.selectbox(
                    "Year",
                    list(range(today.year - 1, today.year + 2)),
                    index=1,
                    key="cal_year",
                )

        st.markdown(build_month_calendar_html(cal_year, cal_month), unsafe_allow_html=True)

        st.markdown('<p class="section-head">Upcoming Closures</p>', unsafe_allow_html=True)
        closures = list_upcoming_closures(today, count=10)
        closure_df = pd.DataFrame(
            [{"Date": d.strftime("%a, %b %d, %Y"), "Reason": r} for d, r in closures]
        )
        st.dataframe(closure_df, use_container_width=True, hide_index=True)

    custom_forecast = (custom_ts, pred_custom) if pred_custom is not None else None

    with tab_chart:
        drag_col, reset_col, _ = st.columns([2, 1, 3])
        with drag_col:
            st.radio(
                "Move chart",
                options=["pan", "zoom"],
                format_func=lambda x: "Pan & drag" if x == "pan" else "Zoom to box",
                horizontal=True,
                key="chart_drag_mode",
                help="Pan: click & drag to move. Zoom: draw a box. Scroll wheel also zooms.",
            )
        with reset_col:
            st.caption("Double-click chart or use ↺ in toolbar to reset view.")

        fig = build_price_chart(
            history,
            chart_months,
            pred_1d if show_forecast else None,
            pred_2d if show_forecast else None,
            trading_dates,
            show_volume=show_volume,
            custom_forecast=custom_forecast if show_forecast else None,
            drag_mode=st.session_state.chart_drag_mode,
            live_price=current_close if live_quote else None,
        )
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CHART_CONFIG)

    with tab_model:
        render_model_insights(history, model_1d, model_2d, r2_1d, r2_2d)
        if model_custom is not None and custom_horizon not in (1, 2):
            st.markdown(f"#### Your +{custom_horizon}-session forecast model")
            st.caption(
                f"Fit on past data: {_explain_r2(r2_custom)}. "
                "Longer horizons are less reliable because the model has fewer exact examples to learn from."
            )


main()
