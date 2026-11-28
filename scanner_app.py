"""
NSE Stock Scanner Pro
---------------------
Chartink jevu stock scanner software (Python + Streamlit).
Run:  python -m streamlit run scanner_app.py

Data: Yahoo Finance (yfinance), daily candles, NSE stocks.
Non-repaint: market chalu hoy tyare aajni adhuri candle kadhi nakhe che (default ON).
"""
import datetime as dt
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

NIFTY50_FALLBACK = [
    "RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "BHARTIARTL", "SBIN", "ITC",
    "LT", "KOTAKBANK", "AXISBANK", "HINDUNILVR", "BAJFINANCE", "MARUTI", "SUNPHARMA",
    "TITAN", "NTPC", "HCLTECH", "ULTRACEMCO", "POWERGRID", "M&M", "ASIANPAINT",
    "BAJAJFINSV", "NESTLEIND", "WIPRO", "ADANIENT", "ADANIPORTS", "ONGC", "COALINDIA",
    "JSWSTEEL", "TATASTEEL", "GRASIM", "TECHM", "HINDALCO", "CIPLA", "DRREDDY",
    "EICHERMOT", "BAJAJ-AUTO", "HEROMOTOCO", "BRITANNIA", "APOLLOHOSP", "SBILIFE",
    "HDFCLIFE", "INDUSINDBK", "SHRIRAMFIN", "TRENT", "BEL", "ETERNAL", "JIOFIN",
]

INDEX_FILES = {
    "Nifty 50": "ind_nifty50list.csv",
    "Nifty 100": "ind_nifty100list.csv",
    "Nifty 200": "ind_nifty200list.csv",
    "Nifty 500": "ind_nifty500list.csv",
    "Nifty Midcap 150": "ind_niftymidcap150list.csv",
    "Nifty Smallcap 250": "ind_niftysmallcap250list.csv",
}

SCANS = {
    "⭐ Strong Trend Score (BUY/SELL)": "8 checks no score (EMA, RSI, MACD, Supertrend, Volume, Breakout). Fakt BUY/SELL vala stocks.",
    "🚀 20-Day Breakout + Volume": "Close chhella 20 divas na high upar, volume spike, ane EMA 50 upar.",
    "📉 20-Day Breakdown + Volume": "Close chhella 20 divas na low niche, volume spike, ane EMA 50 niche.",
    "✨ EMA 20/50 Bullish Crossover (3 days)": "Chhella 3 divas ma EMA 20 e EMA 50 ne upar cross karyo, ane price EMA 200 upar.",
    "🔻 EMA 20/50 Bearish Crossover (3 days)": "Chhella 3 divas ma EMA 20 e EMA 50 ne niche cross karyo, ane price EMA 200 niche.",
    "🔄 Pullback in Uptrend": "Uptrend (EMA 50 > EMA 200) ma RSI 40–50 ane price EMA 20/50 ni najik (2%).",
    "🏔️ Near 52-Week High (3%)": "Price 52-week high thi 3% ni andar.",
    "🔊 Volume Shocker (RVOL ≥ 3)": "Aaj nu volume 20-day average karta 3 guna ke vadhare.",
    "📋 All Stocks (no filter)": "Badha stocks, score pramane sort.",
}


# ───────────────────────── Data ─────────────────────────
@st.cache_data(ttl=24 * 3600, show_spinner=False)
def load_index(name: str):
    url = "https://niftyindices.com/IndexConstituent/" + INDEX_FILES[name]
    err = "unknown error"
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        syms = [str(s).strip().upper() for s in df["Symbol"].dropna()]
        if syms:
            return syms, None
    except Exception as e:  # noqa: BLE001
        err = str(e)
    return list(NIFTY50_FALLBACK), err


def parse_custom(text: str):
    raw = text.replace(",", " ").replace("\n", " ").split()
    out = []
    for s in raw:
        s = s.strip().upper().replace("NSE:", "")
        if s.endswith(".NS"):
            s = s[:-3]
        if s and s not in out:
            out.append(s)
    return out


@st.cache_data(ttl=15 * 60, show_spinner=False)
def download_data(symbols: tuple, period: str = "2y"):
    out = {}
    tickers = [s + ".NS" for s in symbols]
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        try:
            df = yf.download(chunk, period=period, interval="1d", group_by="ticker",
                             auto_adjust=False, threads=True, progress=False)
        except Exception:  # noqa: BLE001
            continue
        if df is None or df.empty:
            continue
        for t in chunk:
            try:
                if isinstance(df.columns, pd.MultiIndex):
                    if t not in df.columns.get_level_values(0):
                        continue
                    d = df[t]
                else:
                    d = df
                d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).copy()
                if len(d) >= 60:
                    out[t[:-3]] = d
            except (KeyError, ValueError):
                continue
    return out


def drop_incomplete(df: pd.DataFrame) -> pd.DataFrame:
    """Market chalu hoy tyare aajni adhuri candle kadhi nakho (no repaint)."""
    now = dt.datetime.now(IST)
    if len(df) and pd.Timestamp(df.index[-1]).date() == now.date() and (now.hour, now.minute) < (15, 30):
        return df.iloc[:-1]
    return df


# ───────────────────────── Indicators ─────────────────────────
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rma(s, n):
    return s.ewm(alpha=1 / n, adjust=False).mean()


def rsi(close, n=14):
    delta = close.diff()
    gain = rma(delta.clip(lower=0), n)
    loss = rma(-delta.clip(upper=0), n)
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0)


def atr(h, l, c, n=14):
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return rma(tr, n)


def supertrend_dir(h, l, c, n=10, mult=3.0):
    """1 = uptrend, -1 = downtrend."""
    a = atr(h, l, c, n).values
    hl2 = ((h + l) / 2).values
    ub, lb, cv = hl2 + mult * a, hl2 - mult * a, c.values
    size = len(cv)
    fu, fl = np.full(size, np.nan), np.full(size, np.nan)
    d = np.ones(size)
    for i in range(size):
        if i == 0 or np.isnan(fu[i - 1]):
            fu[i], fl[i], d[i] = ub[i], lb[i], 1
            continue
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or cv[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or cv[i - 1] < fl[i - 1]) else fl[i - 1]
        if d[i - 1] == 1:
            d[i] = -1 if cv[i] < fl[i] else 1
        else:
            d[i] = 1 if cv[i] > fu[i] else -1
    return pd.Series(d, index=c.index)


def compute(df: pd.DataFrame, rvol_lvl: float) -> pd.DataFrame:
    d = df.copy()
    o, h, l, c, v = d["Open"], d["High"], d["Low"], d["Close"], d["Volume"]
    d["EMA20"], d["EMA50"], d["EMA200"] = ema(c, 20), ema(c, 50), ema(c, 200)
    d["RSI"] = rsi(c, 14)
    macd = ema(c, 12) - ema(c, 26)
    d["MACDH"] = macd - ema(macd, 9)
    d["AvgVol"] = v.rolling(20).mean()
    d["RVOL"] = v / d["AvgVol"].replace(0, np.nan)
    d["HH20"] = h.rolling(20).max().shift(1)
    d["LL20"] = l.rolling(20).min().shift(1)
    d["High52"] = h.rolling(250, min_periods=120).max()
    d["ATR"] = atr(h, l, c, 14)
    d["ST"] = supertrend_dir(h, l, c, 10, 3.0)
    d["TurnCr"] = c * d["AvgVol"] / 1e7
    d["Chg"] = c.pct_change() * 100
    has200 = pd.Series(np.arange(len(d)) >= 199, index=d.index)

    vol_up = (d["RVOL"] >= rvol_lvl) & (c > o)
    vol_dn = (d["RVOL"] >= rvol_lvl) & (c < o)
    d["Bull"] = (
        15 * ((c > d["EMA200"]) & has200) + 15 * (d["EMA20"] > d["EMA50"])
        + 10 * ((d["EMA50"] > d["EMA200"]) & has200) + 15 * d["RSI"].between(55, 75)
        + 10 * (d["MACDH"] > 0) + 10 * (d["ST"] == 1) + 15 * vol_up + 10 * (c > d["HH20"])
    ).astype(int)
    d["Bear"] = (
        15 * ((c < d["EMA200"]) & has200) + 15 * (d["EMA20"] < d["EMA50"])
        + 10 * ((d["EMA50"] < d["EMA200"]) & has200) + 15 * d["RSI"].between(25, 45)
        + 10 * (d["MACDH"] < 0) + 10 * (d["ST"] == -1) + 15 * vol_dn + 10 * (c < d["LL20"])
    ).astype(int)
    return d


def signal_of(bull, bear, turn, p):
    if pd.notna(turn) and turn < p["min_turn"]:
        return "LOW LIQ"
    if bull >= p["strong"] and bull > bear:
        return "STRONG BUY"
    if bull >= p["normal"] and bull > bear:
        return "BUY"
    if bear >= p["strong"] and bear > bull:
        return "STRONG SELL"
    if bear >= p["normal"] and bear > bull:
        return "SELL"
    return "NEUTRAL"


def passes_scan(scan: str, d: pd.DataFrame, sig: str, p) -> bool:
    x = d.iloc[-1]
    c = x["Close"]
    if scan.startswith("⭐"):
        return sig in ("STRONG BUY", "BUY", "STRONG SELL", "SELL")
    if scan.startswith("🚀"):
        return c > x["HH20"] and x["RVOL"] >= p["rvol"] and c > x["EMA50"]
    if scan.startswith("📉"):
        return c < x["LL20"] and x["RVOL"] >= p["rvol"] and c < x["EMA50"]
    if scan.startswith("✨"):
        cross = (d["EMA20"] > d["EMA50"]) & (d["EMA20"].shift(1) <= d["EMA50"].shift(1))
        return bool(cross.iloc[-3:].any()) and x["EMA20"] > x["EMA50"] and c > x["EMA200"]
    if scan.startswith("🔻"):
        cross = (d["EMA20"] < d["EMA50"]) & (d["EMA20"].shift(1) >= d["EMA50"].shift(1))
        return bool(cross.iloc[-3:].any()) and x["EMA20"] < x["EMA50"] and c < x["EMA200"]
    if scan.startswith("🔄"):
        near = abs(c - x["EMA20"]) / x["EMA20"] <= 0.02 or abs(c - x["EMA50"]) / x["EMA50"] <= 0.02
        return c > x["EMA200"] and x["EMA50"] > x["EMA200"] and 40 <= x["RSI"] <= 50 and near
    if scan.startswith("🏔️"):
        return pd.notna(x["High52"]) and c >= 0.97 * x["High52"]
    if scan.startswith("🔊"):
        return x["RVOL"] >= 3
    return True


def run_scan(data: dict, scan: str, p):
    rows, computed = [], {}
    for sym, raw in data.items():
        df = drop_incomplete(raw) if p["closed_only"] else raw
        if len(df) < 60:
            continue
        d = compute(df, p["rvol"])
        computed[sym] = d
        x = d.iloc[-1]
        c = float(x["Close"])
        if not (p["min_price"] <= c <= p["max_price"]):
            continue
        sig = signal_of(x["Bull"], x["Bear"], x["TurnCr"], p)
        if not passes_scan(scan, d, sig, p):
            continue
        is_short = x["Bear"] > x["Bull"]
        risk = 1.5 * x["ATR"]
        sl = c + risk if is_short else c - risk
        tgt = c - 2 * risk if is_short else c + 2 * risk
        rows.append({
            "Stock": sym,
            "Date": pd.Timestamp(d.index[-1]).date(),
            "Price": round(c, 2),
            "Chg %": round(float(x["Chg"]), 2),
            "RSI": round(float(x["RSI"]), 1),
            "RVOL": round(float(x["RVOL"]), 2) if pd.notna(x["RVOL"]) else np.nan,
            "Turnover ₹Cr": round(float(x["TurnCr"]), 1) if pd.notna(x["TurnCr"]) else np.nan,
            "Bull": int(x["Bull"]),
            "Bear": int(x["Bear"]),
            "Signal": sig,
            "Stop Loss": round(float(sl), 2),
            "Target (1:2)": round(float(tgt), 2),
            "vs EMA200 %": round((c / x["EMA200"] - 1) * 100, 1),
        })
    res = pd.DataFrame(rows)
    if not res.empty:
        res["_k"] = res[["Bull", "Bear"]].max(axis=1)
        res = res.sort_values(["_k", "Turnover ₹Cr"], ascending=False).drop(columns="_k").reset_index(drop=True)
        res.index = res.index + 1
    return res, computed


# ───────────────────────── Backtest ─────────────────────────
def backtest(computed: dict, p, hold=20):
    trades = []
    for sym, d in computed.items():
        d = d.iloc[200:]  # EMA200 ready
        if len(d) < 30:
            continue
        o, h, l, c = d["Open"].values, d["High"].values, d["Low"].values, d["Close"].values
        bull, bear, a, turn = d["Bull"].values, d["Bear"].values, d["ATR"].values, d["TurnCr"].values
        dates = d.index
        i, n = 1, len(d)
        while i < n - 1:
            liq_ok = not (turn[i] < p["min_turn"])
            long_sig = bull[i] >= p["strong"] and bull[i] > bear[i] and bull[i - 1] < p["strong"]
            short_sig = p["bt_short"] and bear[i] >= p["strong"] and bear[i] > bull[i] and bear[i - 1] < p["strong"]
            if liq_ok and (long_sig or short_sig) and not np.isnan(a[i]):
                side = 1 if long_sig else -1
                entry = o[i + 1]
                risk = 1.5 * a[i]
                sl = entry - side * risk
                tgt = entry + side * 2 * risk
                result, exit_px, j = None, None, i + 1
                last = min(i + hold, n - 1)
                while j <= last:
                    hit_sl = l[j] <= sl if side == 1 else h[j] >= sl
                    hit_tg = h[j] >= tgt if side == 1 else l[j] <= tgt
                    if hit_sl:  # same candle ma banne -> loss maani lo (conservative)
                        result, exit_px = "LOSS", sl
                        break
                    if hit_tg:
                        result, exit_px = "WIN", tgt
                        break
                    j += 1
                if result is None:
                    j = last
                    exit_px = c[j]
                    result = "TIME EXIT" if last < n - 1 or j - i >= hold else "OPEN"
                r_mult = side * (exit_px - entry) / risk
                trades.append({
                    "Stock": sym, "Side": "BUY" if side == 1 else "SELL",
                    "Signal Date": pd.Timestamp(dates[i]).date(), "Entry": round(entry, 2),
                    "SL": round(sl, 2), "Target": round(tgt, 2), "Exit": round(exit_px, 2),
                    "Exit Date": pd.Timestamp(dates[j]).date(), "Result": result, "R": round(r_mult, 2),
                })
                i = j + 1  # ek trade puro thay pachhi j navo
                continue
            i += 1
    return pd.DataFrame(trades)


# ───────────────────────── UI ─────────────────────────
SIG_COLORS = {
    "STRONG BUY": "background-color:#00A86B;color:white;font-weight:600",
    "BUY": "background-color:#B9F6CA;color:#0B3D2E",
    "STRONG SELL": "background-color:#E53935;color:white;font-weight:600",
    "SELL": "background-color:#FFCDD2;color:#5C0B0B",
    "LOW LIQ": "background-color:#ECEFF1;color:#607D8B",
    "NEUTRAL": "",
}


def style_table(df: pd.DataFrame):
    sty = df.style
    sty = sty.map(lambda s: SIG_COLORS.get(s, ""), subset=["Signal"])
    sty = sty.map(lambda v: "color:#00A86B" if v > 0 else ("color:#E53935" if v < 0 else ""), subset=["Chg %"])
    sty = sty.format(precision=2, na_rep="-")
    return sty


def to_excel(sheets: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
    return buf.getvalue()


def stock_chart(sym: str, d: pd.DataFrame):
    d = d.iloc[-180:]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                 name=sym), row=1, col=1)
    for col, colr in (("EMA20", "#42A5F5"), ("EMA50", "#FFA726"), ("EMA200", "#AB47BC")):
        fig.add_trace(go.Scatter(x=d.index, y=d[col], name=col, line=dict(width=1.3, color=colr)), row=1, col=1)
    vcol = np.where(d["Close"] >= d["Open"], "#26A69A", "#EF5350")
    fig.add_trace(go.Bar(x=d.index, y=d["Volume"], marker_color=vcol, name="Volume", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["Bull"], name="Bull Score", line=dict(color="#00A86B")), row=3, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["Bear"], name="Bear Score", line=dict(color="#E53935")), row=3, col=1)
    fig.update_layout(height=680, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.04))
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


def main():
    st.set_page_config(page_title="NSE Stock Scanner Pro", page_icon="📈", layout="wide")
    st.title("📈 NSE Stock Scanner Pro")
    st.caption("Daily candle • Trend + Momentum + Volume • Bandh candle par j signal (no repaint)")

    with st.sidebar:
        st.header("1️⃣ Stocks")
        uni = st.selectbox("Stock list", list(INDEX_FILES.keys()) + ["Custom list"], index=3)
        custom = ""
        if uni == "Custom list":
            custom = st.text_area("Symbols (comma/new line)", "RELIANCE, HDFCBANK, TCS, INFY, SBIN")

        st.header("2️⃣ Scan")
        scan = st.selectbox("Scan type", list(SCANS.keys()))
        st.caption(SCANS[scan])

        st.header("3️⃣ Settings")
        strong = st.slider("Strong Signal Score", 50, 100, 80, 5)
        normal = st.slider("Normal Signal Score", 40, 95, 65, 5)
        rvol = st.number_input("Volume Spike (RVOL ≥)", 1.0, 10.0, 1.5, 0.1)
        min_turn = st.number_input("Min Avg Turnover (₹ Crore)", 0.0, 10000.0, 10.0, 1.0)
        c1, c2 = st.columns(2)
        min_price = c1.number_input("Min Price", 0.0, 1e6, 20.0, 10.0)
        max_price = c2.number_input("Max Price", 0.0, 1e7, 100000.0, 100.0)
        closed_only = st.checkbox("Fakt bandh candle (no repaint)", True)
        bt_short = st.checkbox("Backtest ma SELL trades pan", False)

        run = st.button("🔍 Run Scan", type="primary", width="stretch")

    p = dict(strong=strong, normal=normal, rvol=rvol, min_turn=min_turn, min_price=min_price,
             max_price=max_price, closed_only=closed_only, bt_short=bt_short)

    if run:
        if uni == "Custom list":
            symbols, err = parse_custom(custom), None
        else:
            symbols, err = load_index(uni)
        if err:
            st.warning(f"{uni} list download na thayu ({err}). Built-in Nifty 50 list vapri che.")
        if not symbols:
            st.error("Koi stock symbol nathi.")
            return
        with st.spinner(f"{len(symbols)} stocks no data download thay che… (Nifty 500 ma 1–2 minute lage)"):
            data = download_data(tuple(symbols))
        if not data:
            st.error("Data na malyo. Internet check karo ane fari try karo.")
            return
        res, computed = run_scan(data, scan, p)
        st.session_state.update(res=res, computed=computed, scan=scan, n_total=len(symbols),
                                n_data=len(data), p=p, at=dt.datetime.now(IST).strftime("%d-%b-%Y %I:%M %p"))

    if "res" not in st.session_state:
        st.info("👈 Daba baju list ane scan pasand karo, pachhi **Run Scan** dabavo.")
        return

    res, computed = st.session_state["res"], st.session_state["computed"]
    m = st.columns(5)
    m[0].metric("Scanned", f'{st.session_state["n_data"]}/{st.session_state["n_total"]}')
    m[1].metric("Matches", len(res))
    if not res.empty:
        m[2].metric("BUY signals", int(res["Signal"].isin(["BUY", "STRONG BUY"]).sum()))
        m[3].metric("SELL signals", int(res["Signal"].isin(["SELL", "STRONG SELL"]).sum()))
    m[4].metric("Updated", st.session_state["at"])

    tab1, tab2, tab3 = st.tabs(["📋 Results", "📊 Chart", "🧪 Backtest"])

    with tab1:
        st.subheader(st.session_state["scan"])
        if res.empty:
            st.warning("Aa scan ma aaje koi stock match nathi thato.")
        else:
            sig_filter = st.multiselect("Signal filter", list(SIG_COLORS.keys()), default=[])
            view = res[res["Signal"].isin(sig_filter)] if sig_filter else res
            st.dataframe(style_table(view), width="stretch", height=min(700, 38 + 35 * len(view)))
            d1, d2 = st.columns(2)
            d1.download_button("⬇️ Excel download", to_excel({"Scan": view}), "scan_results.xlsx",
                               width="stretch")
            d2.download_button("⬇️ CSV download", view.to_csv(index=False).encode(), "scan_results.csv",
                               width="stretch")
            st.caption("Stop Loss = 1.5 × ATR • Target = 2 × risk (1:2). Signal bandh candle par; entry next day.")

    with tab2:
        options = list(res["Stock"]) if not res.empty else sorted(computed.keys())
        if options:
            sym = st.selectbox("Stock", options)
            st.plotly_chart(stock_chart(sym, computed[sym]), width="stretch")

    with tab3:
        st.write("Chhella ~1.5 varsh ma **STRONG** signal aavya tyare shu thayu hot — "
                 "entry next day open, SL 1.5×ATR, target 1:2, max 20 divas.")
        if st.button("▶️ Run Backtest"):
            with st.spinner("Backtest chale che…"):
                st.session_state["bt"] = backtest(computed, st.session_state["p"])
        bt = st.session_state.get("bt")
        if bt is not None:
            if bt.empty:
                st.warning("Koi trade na malyo.")
            else:
                closed = bt[bt["Result"] != "OPEN"]
                wins = (closed["R"] > 0).sum()
                gross_w = closed.loc[closed["R"] > 0, "R"].sum()
                gross_l = -closed.loc[closed["R"] < 0, "R"].sum()
                k = st.columns(5)
                k[0].metric("Trades", len(closed))
                k[1].metric("Win %", f"{(wins / len(closed) * 100) if len(closed) else 0:.1f}%")
                k[2].metric("Avg R / trade", f'{closed["R"].mean() if len(closed) else 0:.2f}')
                k[3].metric("Total R", f'{closed["R"].sum():.1f}')
                k[4].metric("Profit Factor", f"{(gross_w / gross_l) if gross_l > 0 else float('inf'):.2f}")
                per = (closed.groupby("Stock")
                       .agg(Trades=("R", "size"), WinPct=("R", lambda r: round((r > 0).mean() * 100, 1)),
                            TotalR=("R", "sum"))
                       .sort_values("TotalR", ascending=False))
                st.markdown("**Stock-wise result** (jena par strategy saari chali, e stocks par dhyan aapo)")
                st.dataframe(per, width="stretch")
                st.markdown("**Badha trades**")
                st.dataframe(bt, width="stretch", height=400)
                st.download_button("⬇️ Backtest Excel", to_excel({"Trades": bt, "By Stock": per.reset_index()}),
                                   "backtest.xlsx")
                st.caption("Avg R 0 thi upar = strategy e past ma paisa banavya. Bhutkaal nu result "
                           "bhavishya ni guarantee nathi.")

    st.divider()
    st.caption("⚠️ Educational tool. Data: Yahoo Finance (thodu delay hoi shake). Trade pehla chart jaate check karo.")


if __name__ == "__main__":
    main()
