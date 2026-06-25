import numpy as np
import pandas as pd
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import Huber


# ──────────────────────────────────────────
# LIVE DATA FETCH
# ──────────────────────────────────────────

INDIAN_TICKERS = {
    "HDFCBANK":   "HDFCBANK.NS",
    "INFOSYS":    "INFY.NS",
    "ITC":        "ITC.NS",
    "RELIANCE":   "RELIANCE.NS",
    "TCS":        "TCS.NS",
    "WIPRO":      "WIPRO.NS",
    "TATAMOTORS": "TATAMOTORS.NS",
    "SBIN":       "SBIN.NS",
    "BAJFINANCE": "BAJFINANCE.NS",
    "ADANIENT":   "ADANIENT.NS",
}


def fetch_live_data(ticker_name: str, period: str = "2y") -> pd.DataFrame:
    symbol = INDIAN_TICKERS.get(ticker_name, ticker_name + ".NS")
    df = yf.download(symbol, period=period, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data found for {symbol}. Check ticker name.")
    df = df.reset_index()
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df = df.rename(columns={"Date": "Date", "Open": "Open", "High": "High",
                             "Low": "Low", "Close": "Close", "Volume": "Volume"})
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def get_current_price(ticker_name: str) -> dict:
    symbol = INDIAN_TICKERS.get(ticker_name, ticker_name + ".NS")
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.fast_info
        return {
            "current_price": round(float(info.last_price), 2),
            "day_high":      round(float(info.day_high), 2),
            "day_low":       round(float(info.day_low), 2),
            "prev_close":    round(float(info.previous_close), 2),
            "volume":        int(info.last_volume),
            "symbol":        symbol,
        }
    except Exception:
        return {}


# ──────────────────────────────────────────
# TECHNICAL INDICATORS
# ──────────────────────────────────────────

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def compute_macd(series: pd.Series):
    ema12  = series.ewm(span=12, adjust=False).mean()
    ema26  = series.ewm(span=26, adjust=False).mean()
    macd   = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    return macd, signal, macd - signal


def compute_bollinger(series: pd.Series, period: int = 20):
    ma  = series.rolling(period).mean()
    std = series.rolling(period).std()
    return ma + 2*std, ma, ma - 2*std


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"]  - df["Close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for w in [5, 10, 20, 50]:
        df[f"MA_{w}_Ratio"] = df["Close"] / (df["Close"].rolling(w).mean() + 1e-9) - 1
    for w in [9, 21]:
        df[f"EMA_{w}_Ratio"] = df["Close"] / (df["Close"].ewm(span=w, adjust=False).mean() + 1e-9) - 1

    df["Return_1d"] = df["Close"].pct_change(1)
    df["Return_5d"] = df["Close"].pct_change(5)
    for w in [5, 10, 20]:
        df[f"Momentum_{w}_Pct"] = df["Close"] / (df["Close"].shift(w) + 1e-9) - 1
    for w in [5, 10, 20]:
        df[f"Volatility_{w}"] = df["Return_1d"].rolling(w).std()

    df["RSI_14"] = compute_rsi(df["Close"], 14)
    df["RSI_7"]  = compute_rsi(df["Close"], 7)

    df["MACD"], df["MACD_Signal"], df["MACD_Hist"] = compute_macd(df["Close"])

    df["BB_Upper"], df["BB_Mid"], df["BB_Lower"] = compute_bollinger(df["Close"])
    df["BB_Width"]    = (df["BB_Upper"] - df["BB_Lower"]) / (df["BB_Mid"] + 1e-9)
    df["BB_Position"] = (df["Close"] - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"] + 1e-9)

    df["ATR_14"] = compute_atr(df, 14)

    df["Volume_MA_10"]  = df["Volume"].rolling(10).mean()
    df["Volume_Ratio"]  = df["Volume"] / (df["Volume_MA_10"] + 1e-9)
    df["Volume_Change"] = df["Volume"].pct_change()

    df["High_Low_Ratio"] = (df["Close"] - df["Low"]) / (df["High"] - df["Low"] + 1e-9)
    df["Gap"]            = (df["Open"] - df["Close"].shift()) / (df["Close"].shift() + 1e-9)

    # ── Lag returns only (NOT lag prices — those leak the answer) ──
    for lag in [1, 2, 3]:
        df[f"Return_Lag_{lag}"] = df["Return_1d"].shift(lag)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    return df


# Close_Lag features REMOVED — they encode yesterday's price which is
# trivially correlated with tomorrow's price, causing Linear Regression
# to cheat by learning: pred ≈ Close_Lag_1 * constant.
FEATURE_COLS = [
    "MA_5_Ratio", "MA_10_Ratio", "MA_20_Ratio", "MA_50_Ratio",
    "EMA_9_Ratio", "EMA_21_Ratio",
    "Return_1d", "Return_5d",
    "Momentum_5_Pct", "Momentum_10_Pct", "Momentum_20_Pct",
    "Volatility_5", "Volatility_10", "Volatility_20",
    "RSI_14", "RSI_7",
    "MACD", "MACD_Signal", "MACD_Hist",
    "BB_Width", "BB_Position",
    "ATR_14",
    "Volume_Ratio", "Volume_Change",
    "High_Low_Ratio", "Gap",
    "Return_Lag_1", "Return_Lag_2", "Return_Lag_3",
]


# ──────────────────────────────────────────
# TARGET
# ──────────────────────────────────────────

def create_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Target_Price"]     = df["Close"].shift(-1)
    df["Target_Return"]    = (df["Target_Price"] - df["Close"]) / (df["Close"] + 1e-9)
    df["Target_Direction"] = (df["Target_Price"] > df["Close"]).astype(int)
    df.dropna(inplace=True)
    return df


# ──────────────────────────────────────────
# LSTM HELPERS
# ──────────────────────────────────────────

LSTM_LOOKBACK = 30


def build_lstm_sequences(X_scaled: np.ndarray, y: np.ndarray, lookback: int):
    Xs, ys = [], []
    for i in range(lookback, len(X_scaled)):
        Xs.append(X_scaled[i - lookback: i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)


def build_lstm_model(n_features: int) -> Sequential:
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(LSTM_LOOKBACK, n_features)),
        BatchNormalization(),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        BatchNormalization(),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1),
    ])
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss=Huber(delta=0.02)
    )
    return model


# ──────────────────────────────────────────
# METRICS
# ──────────────────────────────────────────

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100
    r2   = r2_score(y_true, y_pred)

    # Directional accuracy: did model predict the move direction correctly?
    actual_dir = np.sign(np.diff(y_true))
    pred_dir   = np.sign(y_pred[1:] - y_true[:-1])
    dir_acc    = np.mean(actual_dir == pred_dir) * 100

    # Within-1% accuracy: % of predictions within 1% of actual price
    within_1pct = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9)) < 0.01) * 100

    return {
        "MAE":              round(float(mae), 4),
        "RMSE":             round(float(rmse), 4),
        "MAPE (%)":         round(float(mape), 4),
        "R²":               round(float(r2), 4),
        "Directional Acc":  round(float(dir_acc), 2),
        "Within 1% Acc":    round(float(within_1pct), 2),
    }


# ──────────────────────────────────────────
# WALK-FORWARD CV (RF & LR only — LSTM CV too slow)
# ──────────────────────────────────────────

def walk_forward_cv(model_cls, params, X, y_return, y_price, closes, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_metrics = []
    for tr_idx, te_idx in tscv.split(X):
        X_tr, X_te = X[tr_idx], X[te_idx]
        yr_tr = y_return[tr_idx]
        yp_te = y_price[te_idx]
        c_te = closes[te_idx]
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_te = sc.transform(X_te)
        m = model_cls(**params)
        m.fit(X_tr, yr_tr)
        preds_return = m.predict(X_te)
        preds_price = c_te * (1 + preds_return)
        fold_metrics.append(regression_metrics(yp_te, preds_price))
    summary = {}
    for key in fold_metrics[0]:
        vals = [f[key] for f in fold_metrics]
        summary[key] = {"mean": round(np.mean(vals), 4), "std": round(np.std(vals), 4)}
    return summary


# ──────────────────────────────────────────
# MAIN TRAINING PIPELINE
# ──────────────────────────────────────────

def train_models(ticker_name: str, run_cv: bool = False):

    # 1. Live data
    df_raw = fetch_live_data(ticker_name)

    # 2. Features + target
    df     = add_indicators(df_raw)
    df     = create_target(df)
    X_df   = df[FEATURE_COLS]
    y      = df["Target_Return"].values
    y_price= df["Target_Price"].values
    dates  = df["Date"].values
    closes = df["Close"].values
    X      = X_df.values

    # 3. 75/25 time-series split (no shuffle)
    split           = int(len(X) * 0.75)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    y_price_train   = y_price[:split]
    y_price_test    = y_price[split:]
    dates_test      = dates[split:]
    closes_test     = closes[split:]

    # StandardScaler for RF & LR
    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # StandardScaler for LSTM (fit on train only to avoid leakage)
    lstm_scaler_X = StandardScaler()
    lstm_scaler_y = StandardScaler()
    lstm_scaler_X.fit(X_train)
    lstm_scaler_y.fit(y_train.reshape(-1, 1))

    X_train_mm = lstm_scaler_X.transform(X_train)
    X_test_mm  = lstm_scaler_X.transform(X_test)
    y_train_mm = lstm_scaler_y.transform(y_train.reshape(-1, 1)).ravel()
    y_test_mm  = lstm_scaler_y.transform(y_test.reshape(-1, 1)).ravel()

    # Build LSTM sequences from train and test separately
    X_seq_tr, y_seq_tr = build_lstm_sequences(X_train_mm, y_train_mm, LSTM_LOOKBACK)
    X_seq_te, y_seq_te = build_lstm_sequences(X_test_mm,  y_test_mm,  LSTM_LOOKBACK)

    y_seq_te_return = lstm_scaler_y.inverse_transform(y_seq_te.reshape(-1, 1)).ravel()
    dates_lstm_te = dates_test[LSTM_LOOKBACK:]   # offset by lookback
    closes_lstm_te= closes_test[LSTM_LOOKBACK:]
    y_lstm_true   = y_price_test[LSTM_LOOKBACK:]

    # ────────────────────
    # Random Forest
    # ────────────────────
    rf = RandomForestRegressor(
        n_estimators=300, max_depth=12,
        min_samples_split=5, random_state=42, n_jobs=-1
    )
    rf.fit(X_train_s, y_train)
    rf_preds_return = rf.predict(X_test_s)
    rf_preds = closes_test * (1 + rf_preds_return)

    # ────────────────────
    # Linear Regression
    # ────────────────────
    lr = LinearRegression()
    lr.fit(X_train_s, y_train)
    lr_preds_return = lr.predict(X_test_s)
    lr_preds = closes_test * (1 + lr_preds_return)

    # ────────────────────
    # XGBoost
    # ────────────────────
    xgb = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1)
    xgb.fit(X_train_s, y_train)
    xgb_preds_return = xgb.predict(X_test_s)
    xgb_preds = closes_test * (1 + xgb_preds_return)

    # ────────────────────
    # LSTM
    # ────────────────────
    lstm_model = build_lstm_model(n_features=X_seq_tr.shape[2])
    early_stop = EarlyStopping(monitor="val_loss", patience=10,
                               restore_best_weights=True, verbose=0)
    lstm_model.fit(
        X_seq_tr, y_seq_tr,
        epochs=60, batch_size=32,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=0,
    )
    lstm_preds_return = lstm_scaler_y.inverse_transform(
        lstm_model.predict(X_seq_te, verbose=0).reshape(-1, 1)
    ).ravel()
    lstm_preds = closes_lstm_te * (1 + lstm_preds_return)

    # ────────────────────
    # Metrics
    # ────────────────────
    metrics_all = {
        "Random Forest":     regression_metrics(y_price_test, rf_preds),
        "Linear Regression": regression_metrics(y_price_test, lr_preds),
        "XGBoost":           regression_metrics(y_price_test, xgb_preds),
        "LSTM":              regression_metrics(y_lstm_true, lstm_preds),
    }

    # ────────────────────
    # Walk-forward CV
    # ────────────────────
    cv_results = {}
    if run_cv:
        cv_results["Random Forest"] = walk_forward_cv(
            RandomForestRegressor,
            dict(n_estimators=300, max_depth=12, min_samples_split=5,
                 random_state=42, n_jobs=-1),
            X, y, y_price, closes
        )
        cv_results["Linear Regression"] = walk_forward_cv(
            LinearRegression, {}, X, y, y_price, closes
        )

    # ────────────────────
    # Results DataFrame
    # ────────────────────
    results = pd.DataFrame({
        "Date":                    pd.to_datetime(dates_test),
        "Prev_Close":              closes_test,
        "Actual_Close":            y_price_test,
        "Random_Forest_Pred":      np.round(rf_preds, 2),
        "Linear_Regression_Pred":  np.round(lr_preds, 2),
        "XGBoost_Pred":            np.round(xgb_preds, 2),
        "Random_Forest_Error":     np.abs(y_price_test - rf_preds).round(2),
        "Linear_Regression_Error": np.abs(y_price_test - lr_preds).round(2),
        "XGBoost_Error":           np.abs(y_price_test - xgb_preds).round(2),
    })

    lstm_df = pd.DataFrame({
        "Date":        pd.to_datetime(dates_lstm_te),
        "LSTM_Pred":   np.round(lstm_preds, 2),
        "LSTM_Error":  np.abs(y_lstm_true - lstm_preds).round(2),
        "LSTM_Actual": np.round(y_lstm_true, 2),
    })
    results = results.merge(lstm_df, on="Date", how="left")
    results = results.sort_values("Date").reset_index(drop=True)

    # ────────────────────
    # Best model by RMSE
    # ────────────────────
    best_model = min(metrics_all, key=lambda x: metrics_all[x]["RMSE"])

    # ────────────────────
    # Feature importance (RF)
    # ────────────────────
    feature_importance = pd.Series(
        rf.feature_importances_, index=FEATURE_COLS
    ).sort_values(ascending=False)

    # ────────────────────
    # Next-day predictions
    # ────────────────────
    latest_s    = scaler.transform(X_df.iloc[[-1]].values)
    last_win_mm = lstm_scaler_X.transform(X[-LSTM_LOOKBACK:]).reshape(1, LSTM_LOOKBACK, X.shape[1])
    lstm_next_return = float(lstm_scaler_y.inverse_transform(
        lstm_model.predict(last_win_mm, verbose=0).reshape(-1, 1)
    ).ravel()[0])

    curr_close = closes[-1]
    
    next_day_preds = {
        "Random Forest":     round(curr_close * (1 + float(rf.predict(latest_s)[0])), 2),
        "Linear Regression": round(curr_close * (1 + float(lr.predict(latest_s)[0])), 2),
        "XGBoost":           round(curr_close * (1 + float(xgb.predict(latest_s)[0])), 2),
        "LSTM":              round(curr_close * (1 + lstm_next_return), 2),
    }

    return {
        "ticker":             ticker_name,
        "results":            results,
        "metrics":            metrics_all,
        "cv_results":         cv_results,
        "best_model":         best_model,
        "feature_importance": feature_importance,
        "next_day_preds":     next_day_preds,
        "model_names":        ["Random Forest", "Linear Regression", "XGBoost", "LSTM"],
        "models":             {"Random Forest": rf, "Linear Regression": lr,
                               "XGBoost": xgb, "LSTM": lstm_model},
        "scaler":             scaler,
        "df_raw":             df_raw,
    }


# ──────────────────────────────────────────
# HISTORICAL DATE BACKTEST
# Train on all data strictly BEFORE selected date,
# predict that date's close, reveal actual price.
# ──────────────────────────────────────────

def backtest_single_date(ticker_name: str, target_date: str):
    """
    Honest single-date backtest:
      1. Fetch full history for the ticker.
      2. Keep only rows strictly BEFORE target_date as training data.
      3. Train RF, LR, LSTM on that past-only window.
      4. Predict the close price ON target_date.
      5. Return predictions vs the known actual price.

    Parameters
    ----------
    ticker_name : str   e.g. "RELIANCE"
    target_date : str   e.g. "2024-06-15"

    Returns
    -------
    dict with keys:
        target_date, actual_price,
        predictions  {model: predicted_price},
        errors       {model: {abs_error, pct_error, within_1pct}},
        winner,
        context_df   (last 10 days before target for the chart)
    """
    target_dt = pd.Timestamp(target_date)

    # 1. Full raw history
    df_raw = fetch_live_data(ticker_name, period="5y")

    # 2. Feature engineering on full history (rolling indicators need history)
    df_feat = add_indicators(df_raw)
    df_feat = create_target(df_feat)

    # 3. Confirm target date exists as a trading day in raw data
    raw_dates = df_raw["Date"].dt.normalize()
    if target_dt.normalize() not in raw_dates.values:
        raise ValueError(
            f"{target_date} is not a trading day in the dataset. "
            "Pick a weekday the market was open."
        )

    # 4. actual_price = Close ON the selected date (from raw data — no leakage)
    actual_row = df_raw[df_raw["Date"].dt.normalize() == target_dt.normalize()]
    actual_price = float(actual_row["Close"].iloc[0])

    # 5. Training window: all feature rows strictly BEFORE the selected date.
    #    The LAST row of train_df has features computed from the day before
    #    the selected date — this is exactly what the model sees at prediction time.
    train_df = df_feat[df_feat["Date"].dt.normalize() < target_dt.normalize()].copy()

    if len(train_df) < 100:
        raise ValueError(
            f"Only {len(train_df)} training rows before {target_date}. "
            "Pick a later date — need at least 100 days of history."
        )

    # 6. Feature vector for prediction = the LAST row of train_df
    #    (features of the day immediately before the selected date)
    #    This is what was knowable at market close the day before.
    X_pred_raw = train_df[FEATURE_COLS].iloc[[-1]].values  # shape (1, n_features)

    # 7. Prepare training arrays
    X_train = train_df[FEATURE_COLS].values
    y_train_return = train_df["Target_Return"].values

    # ── StandardScaler (RF & LR) ──
    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_pred_s  = scaler.transform(X_pred_raw)

    # ── StandardScaler (LSTM) ──
    mm_X = StandardScaler()
    mm_y = StandardScaler()
    mm_X.fit(X_train)
    mm_y.fit(y_train_return.reshape(-1, 1))

    X_train_mm = mm_X.transform(X_train)
    y_train_mm = mm_y.transform(y_train_return.reshape(-1, 1)).ravel()

    # 7. Train RF
    rf = RandomForestRegressor(
        n_estimators=300, max_depth=12,
        min_samples_split=5, random_state=42, n_jobs=-1
    )
    rf.fit(X_train_s, y_train_return)
    rf_pred_return = float(rf.predict(X_pred_s)[0])

    # 8. Train LR
    lr = LinearRegression()
    lr.fit(X_train_s, y_train_return)
    lr_pred_return = float(lr.predict(X_pred_s)[0])

    # 8b. Train XGBoost
    xgb = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1)
    xgb.fit(X_train_s, y_train_return)
    xgb_pred_return = float(xgb.predict(X_pred_s)[0])

    # 9. Train LSTM — need last LSTM_LOOKBACK rows from training set
    if len(X_train_mm) < LSTM_LOOKBACK + 10:
        lstm_pred_return = None   # not enough history
    else:
        X_seq, y_seq = build_lstm_sequences(X_train_mm, y_train_mm, LSTM_LOOKBACK)

        lstm_model = build_lstm_model(n_features=X_train.shape[1])
        early_stop = EarlyStopping(monitor="val_loss", patience=8,
                                   restore_best_weights=True, verbose=0)
        lstm_model.fit(
            X_seq, y_seq,
            epochs=50, batch_size=32,
            validation_split=0.1,
            callbacks=[early_stop],
            verbose=0,
        )
        # Predict: use last LSTM_LOOKBACK rows of training set as the input window
        last_window = X_train_mm[-LSTM_LOOKBACK:].reshape(1, LSTM_LOOKBACK, X_train.shape[1])
        lstm_pred_scaled = lstm_model.predict(last_window, verbose=0).ravel()
        lstm_pred_return = float(mm_y.inverse_transform(lstm_pred_scaled.reshape(-1, 1)).ravel()[0])

    # 10. Build results
    prev_close = float(train_df["Close"].iloc[-1])
    
    predictions = {
        "Random Forest":     round(prev_close * (1 + rf_pred_return), 2),
        "Linear Regression": round(prev_close * (1 + lr_pred_return), 2),
        "XGBoost":           round(prev_close * (1 + xgb_pred_return), 2),
    }
    if lstm_pred_return is not None:
        predictions["LSTM"] = round(prev_close * (1 + lstm_pred_return), 2)

    errors = {}
    for name, pred in predictions.items():
        abs_err  = abs(actual_price - pred)
        pct_err  = (abs_err / actual_price) * 100
        w1       = pct_err < 1.0
        errors[name] = {
            "abs_error":   round(abs_err, 2),
            "pct_error":   round(pct_err, 4),
            "within_1pct": w1,
        }

    winner = min(errors, key=lambda x: errors[x]["abs_error"])

    # 11. Context: last 30 trading days around the target date for the chart
    context_start = target_dt - pd.Timedelta(days=45)
    context_end   = target_dt + pd.Timedelta(days=5)
    context_df = df_raw[
        (df_raw["Date"] >= context_start) &
        (df_raw["Date"] <= context_end)
    ][["Date", "Close"]].copy()

    return {
        "target_date":   target_date,
        "actual_price":  round(actual_price, 2),
        "prev_close":    round(prev_close, 2),
        "predictions":   predictions,
        "errors":        errors,
        "winner":        winner,
        "context_df":    context_df,
        "train_size":    len(train_df),
    }