import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

st.title("📊 Stock Prediction App")

st.caption("Examples: AAPL, TSLA, NVDA, INFY.NS, TCS.NS, BTC-USD")
stock = st.text_input(
    "Enter ANY Stock Ticker (US, India, Crypto, etc.)",
    value="AAPL"
).upper()

period = st.selectbox(
    "Select Prediction Duration",
    ["3mo", "6mo", "1y"]
)

data = yf.download(stock, period=period)

if data.empty:
    st.error("❌ Invalid ticker or no data found. Try AAPL, TSLA, INFY.NS etc.")
    st.stop()

st.subheader("Stock Data")
st.write(data.tail())

data["MA_5"] = data["Close"].rolling(window=5).mean()
data["MA_20"] = data["Close"].rolling(window=20).mean()
data["Daily_Return"] = data["Close"].pct_change()
data["Volatility"] = data["Daily_Return"].rolling(window=5).std()

data["Lag_1"] = data["Close"].shift(1)
data["Lag_2"] = data["Close"].shift(2)
data["Lag_3"] = data["Close"].shift(3)

data = data.dropna()

X = data[[
    "Lag_1", "Lag_2", "Lag_3",
    "MA_5", "MA_20",
    "Daily_Return",
    "Volatility"
]]

y = data["Close"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

st.subheader("📈 Actual vs Predicted Price")

fig, ax = plt.subplots()
ax.plot(y_test.values, label="Actual Price")
ax.plot(predictions, label="Predicted Price")
ax.legend()

st.pyplot(fig)

last_price = float(data["Close"].iloc[-1])
pred_price = float(predictions[-1])
change = (pred_price - last_price) / last_price * 100

st.subheader("📌 Recommendation")

if change > 2:
    st.success("📈 STRONG BUY (Uptrend predicted)")
elif change > 0:
    st.info("📊 WEAK BUY (Mild uptrend)")
elif change < -2:
    st.error("📉 STRONG SELL (Downtrend)")
else:
    st.warning("⚖️ HOLD (Sideways market)")

st.subheader("📊 Stock Trend")

fig2, ax2 = plt.subplots()
ax2.plot(data["Close"])
st.pyplot(fig2)