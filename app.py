# app.py
import streamlit as st
import pandas as pd
from datetime import datetime
import plotly.graph_objs as go
import time

from streamlit_autorefresh import st_autorefresh
from trader import SimpleTrader
from data_service import get_live_tick


st.set_page_config(page_title="AI Trader", layout="wide")
st.title("📈 AI Auto Trader – LIVE Engine")


# --------------------------------------------------------------
# AUTO REFRESH (EVERY 2 SECONDS)
# --------------------------------------------------------------
st_autorefresh(interval=2000, key="tick")


# --------------------------------------------------------------
# STATE
# --------------------------------------------------------------
if "trader" not in st.session_state:
    st.session_state.trader = SimpleTrader()

if "running" not in st.session_state:
    st.session_state.running = False

symbol = st.sidebar.text_input("Stock Symbol", "AAPL").upper()

if st.sidebar.button("Start"):
    st.session_state.running = True

if st.sidebar.button("Stop"):
    st.session_state.running = False

if st.sidebar.button("Reset"):
    st.session_state.trader = SimpleTrader()
    st.session_state.running = False


# --------------------------------------------------------------
# PRICE & ACTION UPDATE
# --------------------------------------------------------------
if st.session_state.running:
    price = get_live_tick(symbol)
    action = st.session_state.trader.update(symbol, price)
else:
    price = None
    action = "STOPPED"

st.subheader(f"{symbol} Price: {price}")
st.write(f"**Action:** `{action}`")


# --------------------------------------------------------------
# CANDLE CHART
# --------------------------------------------------------------
hist = st.session_state.trader.history

if len(hist) >= 5:
    df = pd.DataFrame(hist)
    df["dt"] = df["time"].apply(datetime.fromtimestamp)

    # candlestick every 5 ticks
    candles = []
    window = 5
    for i in range(0, len(df), window):
        chunk = df.iloc[i:i+window]
        if len(chunk) < 1:
            continue
        candles.append({
            "time": chunk["dt"].iloc[-1],
            "open": chunk["price"].iloc[0],
            "close": chunk["price"].iloc[-1],
            "high": chunk["price"].max(),
            "low": chunk["price"].min()
        })

    cdf = pd.DataFrame(candles)

    fig = go.Figure(data=[
        go.Candlestick(
            x=cdf["time"],
            open=cdf["open"],
            high=cdf["high"],
            low=cdf["low"],
            close=cdf["close"]
        )
    ])

    # BUY markers
    buys = [t for t in st.session_state.trader.trade_log if t["type"] == "BUY"]
    if buys:
        bdf = pd.DataFrame(buys)
        bdf["dt"] = bdf["time"].apply(datetime.fromtimestamp)
        fig.add_trace(go.Scatter(
            x=bdf["dt"], y=bdf["price"],
            mode="markers",
            marker_symbol="triangle-up",
            marker_color="green",
            marker_size=12,
            name="BUY"
        ))

    # SELL markers
    sells = [t for t in st.session_state.trader.trade_log if t["type"] == "SELL"]
    if sells:
        sdf = pd.DataFrame(sells)
        sdf["dt"] = sdf["time"].apply(datetime.fromtimestamp)
        fig.add_trace(go.Scatter(
            x=sdf["dt"], y=sdf["price"],
            mode="markers",
            marker_symbol="triangle-down",
            marker_color="red",
            marker_size=12,
            name="SELL"
        ))

    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------------------
# STATS
# --------------------------------------------------------------
if price:
    st.write("### Portfolio Stats")
    st.json(st.session_state.trader.stats(price))


# --------------------------------------------------------------
# TRADE LOG
# --------------------------------------------------------------
log = st.session_state.trader.trade_log
if log:
    log_df = pd.DataFrame(log)
    log_df["datetime"] = log_df["time"].apply(datetime.fromtimestamp)
    st.write("### Trades")
    st.dataframe(log_df[::-1], use_container_width=True)
