import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


st.set_page_config(
    page_title="Stock Price Prediction System",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Price Prediction System")

st.caption(
    "Time-Series Forecasting using Historical Stock Market Data "
    "and Regression-Based Machine Learning"
)


st.sidebar.header("⚙️ Stock Configuration")

stock = st.sidebar.text_input(
    "Enter Stock Ticker",
    value="AAPL"
).upper()

period = st.sidebar.selectbox(
    "Select Historical Data Period",
    ["3mo", "6mo", "1y", "2y", "5y"],
    index=2
)

predict_button = st.sidebar.button("🚀 Run Prediction")


# ==========================================================
# DOWNLOAD STOCK DATA
# ==========================================================

if predict_button or stock:

    try:

        data = yf.download(
            stock,
            period=period,
            auto_adjust=True,
            progress=False
        )

    except Exception as e:

        st.error(f"Error downloading stock data: {e}")
        st.stop()


    # ======================================================
    # CHECK DATA
    # ======================================================

    if data.empty:

        st.error(
            "❌ Invalid ticker or no data found.\n\n"
            "Try examples such as:\n"
            "AAPL, TSLA, NVDA, INFY.NS, TCS.NS, RELIANCE.NS, BTC-USD"
        )

        st.stop()


    # ======================================================
    # HANDLE YFINANCE MULTI-INDEX
    # ======================================================

    if isinstance(data.columns, pd.MultiIndex):

        data.columns = data.columns.get_level_values(0)


    data = data.dropna()


    # ======================================================
    # BASIC STOCK INFORMATION
    # ======================================================

    st.subheader("📊 Stock Overview")

    latest_price = float(data["Close"].iloc[-1])
    highest_price = float(data["High"].max())
    lowest_price = float(data["Low"].min())

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Latest Price",
        f"{latest_price:.2f}"
    )

    col2.metric(
        "Period High",
        f"{highest_price:.2f}"
    )

    col3.metric(
        "Period Low",
        f"{lowest_price:.2f}"
    )


    # ======================================================
    # HISTORICAL DATA
    # ======================================================

    st.subheader("📋 Historical Stock Data")

    st.dataframe(
        data.tail(10),
        use_container_width=True
    )


    # ======================================================
    # FEATURE ENGINEERING
    # ======================================================

    # Moving averages
    data["MA_5"] = data["Close"].rolling(
        window=5
    ).mean()

    data["MA_20"] = data["Close"].rolling(
        window=20
    ).mean()


    # Daily percentage return
    data["Daily_Return"] = (
        data["Close"].pct_change()
    )


    # Rolling volatility
    data["Volatility"] = (
        data["Daily_Return"]
        .rolling(window=5)
        .std()
    )


    # Lag features
    data["Lag_1"] = data["Close"].shift(1)
    data["Lag_2"] = data["Close"].shift(2)
    data["Lag_3"] = data["Close"].shift(3)


    # Remove missing values created by
    # rolling windows and lag features

    data = data.dropna()


    # ======================================================
    # SELECT FEATURES
    # ======================================================

    features = [
        "Lag_1",
        "Lag_2",
        "Lag_3",
        "MA_5",
        "MA_20",
        "Daily_Return",
        "Volatility"
    ]

    X = data[features]

    y = data["Close"]


    # ======================================================
    # TIME-SERIES TRAIN / TEST SPLIT
    # ======================================================

    # 80% training
    # 20% testing
    #
    # IMPORTANT:
    # shuffle=False because stock data is time-series data.

    split_index = int(
        len(data) * 0.8
    )

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]


    # ======================================================
    # TRAIN LINEAR REGRESSION MODEL
    # ======================================================

    model = LinearRegression()

    model.fit(
        X_train,
        y_train
    )


    # ======================================================
    # MAKE PREDICTIONS
    # ======================================================

    predictions = model.predict(
        X_test
    )


    # ======================================================
    # MODEL EVALUATION
    # ======================================================

    # Mean Absolute Error

    mae = mean_absolute_error(
        y_test,
        predictions
    )


    # Root Mean Squared Error

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )


    # R² Score

    r2 = r2_score(
        y_test,
        predictions
    )


    # ======================================================
    # PREDICTION ACCURACY
    # ======================================================

    actual_prices = y_test.values

    predicted_prices = predictions


    # Mean Absolute Percentage Error

    mape = np.mean(
        np.abs(
            (actual_prices - predicted_prices)
            / actual_prices
        )
    ) * 100


    # Convert MAPE into an intuitive
    # accuracy-like score

    prediction_accuracy = max(
        0,
        100 - mape
    )


    # ======================================================
    # DIRECTIONAL ACCURACY
    # ======================================================

    # Check whether the model correctly
    # predicted UP or DOWN movement.

    actual_direction = np.sign(
        np.diff(actual_prices)
    )

    predicted_direction = np.sign(
        np.diff(predicted_prices)
    )


    directional_accuracy = (
        np.mean(
            actual_direction ==
            predicted_direction
        )
        * 100
    )


    # ======================================================
    # MODEL PERFORMANCE DISPLAY
    # ======================================================

    st.subheader("🧠 Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Prediction Accuracy",
        f"{prediction_accuracy:.2f}%"
    )

    col2.metric(
        "Directional Accuracy",
        f"{directional_accuracy:.2f}%"
    )

    col3.metric(
        "MAE",
        f"{mae:.2f}"
    )

    col4.metric(
        "R² Score",
        f"{r2:.3f}"
    )


    # ======================================================
    # ACCURACY JUDGER
    # ======================================================

    st.subheader("🎯 Prediction Accuracy Judge")

    if directional_accuracy >= 70:

        st.success(
            f"🟢 Excellent Prediction Performance\n\n"
            f"The model correctly predicted the direction "
            f"of price movement {directional_accuracy:.2f}% "
            f"of the time."
        )

    elif directional_accuracy >= 60:

        st.info(
            f"🟡 Good Prediction Performance\n\n"
            f"The model correctly predicted the direction "
            f"{directional_accuracy:.2f}% of the time."
        )

    elif directional_accuracy >= 50:

        st.warning(
            f"🟠 Moderate Prediction Performance\n\n"
            f"The model correctly predicted the direction "
            f"{directional_accuracy:.2f}% of the time."
        )

    else:

        st.error(
            f"🔴 Weak Prediction Performance\n\n"
            f"The model correctly predicted the direction "
            f"only {directional_accuracy:.2f}% of the time."
        )


    # ======================================================
    # ACTUAL VS PREDICTED GRAPH
    # ======================================================

    st.subheader(
        "📈 Actual vs Predicted Stock Price"
    )

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    ax.plot(
        y_test.index,
        y_test.values,
        label="Actual Price"
    )

    ax.plot(
        y_test.index,
        predictions,
        label="Predicted Price"
    )

    ax.set_title(
        f"{stock} - Actual vs Predicted Price"
    )

    ax.set_xlabel(
        "Date"
    )

    ax.set_ylabel(
        "Stock Price"
    )

    ax.legend()

    ax.grid(
        True,
        alpha=0.3
    )

    plt.xticks(
        rotation=45
    )

    st.pyplot(fig)


    # ======================================================
    # HISTORICAL STOCK TREND
    # ======================================================

    st.subheader(
        "📊 Historical Stock Trend"
    )

    fig2, ax2 = plt.subplots(
        figsize=(12, 5)
    )

    ax2.plot(
        data.index,
        data["Close"],
        label="Closing Price"
    )

    ax2.plot(
        data.index,
        data["MA_5"],
        label="5-Day Moving Average"
    )

    ax2.plot(
        data.index,
        data["MA_20"],
        label="20-Day Moving Average"
    )

    ax2.set_title(
        f"{stock} - Historical Price Trend"
    )

    ax2.set_xlabel(
        "Date"
    )

    ax2.set_ylabel(
        "Price"
    )

    ax2.legend()

    ax2.grid(
        True,
        alpha=0.3
    )

    plt.xticks(
        rotation=45
    )

    st.pyplot(fig2)


    # ======================================================
    # PREDICTED TREND
    # ======================================================

    st.subheader(
        "🔮 Predicted Trend"
    )

    predicted_last = float(
        predictions[-1]
    )

    predicted_change = (
        (predicted_last - latest_price)
        / latest_price
    ) * 100


    col1, col2 = st.columns(2)

    col1.metric(
        "Latest Actual Price",
        f"{latest_price:.2f}"
    )

    col2.metric(
        "Latest Predicted Price",
        f"{predicted_last:.2f}",
        f"{predicted_change:+.2f}%"
    )


    # ======================================================
    # TREND JUDGER
    # ======================================================

    if predicted_change > 2:

        st.success(
            "📈 Predicted Trend: Strong Upward Movement"
        )

    elif predicted_change > 0:

        st.info(
            "📈 Predicted Trend: Mild Upward Movement"
        )

    elif predicted_change < -2:

        st.error(
            "📉 Predicted Trend: Strong Downward Movement"
        )

    else:

        st.warning(
            "⚖️ Predicted Trend: Relatively Stable"
        )


    # ======================================================
    # REGRESSION COEFFICIENTS
    # ======================================================

    st.subheader(
        "🔍 Regression Feature Analysis"
    )

    coefficients = pd.DataFrame({

        "Feature": features,

        "Coefficient": model.coef_

    })


    coefficients["Absolute Impact"] = (
        coefficients["Coefficient"].abs()
    )


    coefficients = coefficients.sort_values(
        "Absolute Impact",
        ascending=False
    )


    st.dataframe(
        coefficients,
        use_container_width=True
    )


    # ======================================================
    # PROJECT INFORMATION
    # ======================================================

    st.subheader(
        "ℹ️ About This Project"
    )

    st.write(
        """
        This Stock Price Prediction System uses historical
        stock market data to perform time-series forecasting
        using a Linear Regression machine learning model.

        The system performs feature engineering using lagged
        stock prices, moving averages, daily returns and
        volatility.

        The dataset is divided chronologically into training
        and testing sets to preserve the time-series structure.

        Model performance is evaluated using MAE, RMSE and
        R² score. Prediction Accuracy and Directional Accuracy
        are also calculated to evaluate forecasting performance.

        The system visualizes historical trends and compares
        actual stock prices with model predictions.
        """
    )
    st.warning(
        "⚠️ This project is for educational and demonstration "
        "purposes only. Stock market predictions are uncertain "
        "and should not be considered financial advice."
    )
