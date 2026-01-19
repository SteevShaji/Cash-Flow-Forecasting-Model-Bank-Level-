import pandas as pd
import numpy as np
import pickle
from tensorflow.keras.models import load_model


# =====================================================
# LOAD LSTM MODEL + CONFIG (NO SCALER)
# =====================================================
def _load_assets(
    model_path="account_lstm_model.keras",
    config_path="account_config.pkl"
):
    model = load_model(model_path)

    try:
        with open(config_path, "rb") as f:
            config = pickle.load(f)
    except Exception:
        config = {}

    return model, config


# =====================================================
# CREATE INPUT SEQUENCE
# =====================================================
def _create_sequence(df, lookback, features):
    data = df[features].tail(lookback)
    if len(data) < lookback:
        return None
    return data.values.astype(float)


# =====================================================
# MAIN LSTM INFERENCE FUNCTION (SAFE DIMENSIONS)
# =====================================================
def run_account_lstm_inference(
    df,
    horizon=7,
    model_path="account_lstm_model.keras",
    config_path="account_config.pkl"
):
    """
    Output:
    Date | Account_ID | Predicted_Inflow | Predicted_Outflow | Model
    """

    model, config = _load_assets(model_path, config_path)

    lookback = int(config.get("lookback", 30))
    features = config.get("features", ["Inflow_INR", "Outflow_INR"])
    feature_dim = len(features)

    forecasts = []

    for account_id, g in df.groupby("Account_ID"):
        g = g.sort_values("Date")

        seq_raw = _create_sequence(g, lookback, features)
        if seq_raw is None:
            continue

        seq = seq_raw.reshape((1, lookback, feature_dim))

        last_date = g["Date"].max()
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=horizon,
            freq="D"
        )

        for d in future_dates:
            pred = model.predict(seq, verbose=0)[0]

            # Normalize prediction length
            if pred.shape[0] < feature_dim:
                padded = np.zeros(feature_dim)
                padded[: pred.shape[0]] = pred
                pred = padded
            elif pred.shape[0] > feature_dim:
                pred = pred[:feature_dim]

            inflow = float(pred[0]) if feature_dim >= 1 else 0.0
            outflow = float(pred[1]) if feature_dim >= 2 else 0.0

            forecasts.append({
                "Date": d,
                "Account_ID": account_id,
                "Predicted_Inflow": max(inflow, 0),
                "Predicted_Outflow": max(outflow, 0),
                "Model": "LSTM"
            })

            # roll window safely
            seq = np.roll(seq, -1, axis=1)
            seq[0, -1, :] = pred

    return pd.DataFrame(forecasts)


# =====================================================
# TEST LOAD
# =====================================================
if __name__ == "__main__":
    print("LSTM inference module loaded successfully.")
