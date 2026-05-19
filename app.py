from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "store_sales.csv"
MODEL_DIR = BASE_DIR / "models"
SEQ_LENGTH = 45

MODEL_OPTIONS = {
    "Sorted LSTM model": {
        "model": MODEL_DIR / "lstm_model_sorted.pkl",
        "scaler_x": MODEL_DIR / "scaler_X_sorted.pkl",
        "scaler_y": MODEL_DIR / "scaler_y_sorted.pkl",
        "sort_dates": True,
    },
    "Original LSTM model": {
        "model": MODEL_DIR / "lstm_model.pkl",
        "scaler_x": MODEL_DIR / "scaler_X.pkl",
        "scaler_y": MODEL_DIR / "scaler_y.pkl",
        "sort_dates": False,
    },
}


st.set_page_config(page_title="Store Sales Forecast", layout="wide")


@st.cache_data
def load_sales_data(sort_dates: bool) -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    if sort_dates:
        df = df.sort_values("date").reset_index(drop=True)

    sales_df = df[["sales"]].copy()
    sales_df["date"] = pd.date_range(start="2005-01-01", periods=len(sales_df))
    return sales_df.set_index("date")


@st.cache_resource
def load_artifacts(model_path: Path, scaler_x_path: Path, scaler_y_path: Path):
    model = joblib.load(model_path)
    scaler_x = joblib.load(scaler_x_path)
    scaler_y = joblib.load(scaler_y_path)
    return model, scaler_x, scaler_y


def forecast_sales(
    sales_df: pd.DataFrame,
    model,
    scaler_x,
    scaler_y,
    horizon: int,
) -> pd.DataFrame:
    recent_sales = sales_df["sales"].tail(SEQ_LENGTH).to_numpy().reshape(-1, 1)
    current_sequence = scaler_x.transform(recent_sales).reshape(SEQ_LENGTH, 1)

    scaled_predictions = []
    progress = st.progress(0, text="Generating forecast...")

    for step in range(horizon):
        prediction = model.predict(
            current_sequence.reshape(1, SEQ_LENGTH, 1),
            verbose=0,
        )
        scaled_predictions.append(prediction[0, 0])
        current_sequence = np.vstack([current_sequence[1:], prediction.reshape(1, 1)])
        progress.progress((step + 1) / horizon, text="Generating forecast...")

    progress.empty()

    predicted_sales = scaler_y.inverse_transform(
        np.array(scaled_predictions).reshape(-1, 1)
    ).flatten()

    future_dates = pd.date_range(
        start=sales_df.index.max() + pd.Timedelta(days=1),
        periods=horizon,
        freq="D",
    )

    return pd.DataFrame({"forecast_sales": predicted_sales}, index=future_dates)


st.title("Store Sales Forecast")

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", list(MODEL_OPTIONS.keys()))
    horizon = st.slider("Forecast days", min_value=7, max_value=90, value=30, step=1)
    history_days = st.slider(
        "Historical days shown",
        min_value=60,
        max_value=365,
        value=200,
        step=5,
    )

selected_model = MODEL_OPTIONS[model_name]
sales = load_sales_data(selected_model["sort_dates"])
model, scaler_x, scaler_y = load_artifacts(
    selected_model["model"],
    selected_model["scaler_x"],
    selected_model["scaler_y"],
)
forecast = forecast_sales(sales, model, scaler_x, scaler_y, horizon)

latest_sales = float(sales["sales"].iloc[-1])
average_sales = float(sales["sales"].tail(history_days).mean())
forecast_average = float(forecast["forecast_sales"].mean())

metric_cols = st.columns(3)
metric_cols[0].metric("Latest sales", f"{latest_sales:,.2f}")
metric_cols[1].metric(f"{history_days}-day average", f"{average_sales:,.2f}")
metric_cols[2].metric("Forecast average", f"{forecast_average:,.2f}")

chart_data = pd.concat(
    [
        sales["sales"].tail(history_days).rename("Historical sales"),
        forecast["forecast_sales"].rename("Forecast sales"),
    ],
    axis=1,
)

st.line_chart(chart_data, use_container_width=True)

st.subheader("Forecast Table")
st.dataframe(
    forecast.rename_axis("date").reset_index(),
    use_container_width=True,
    hide_index=True,
)
