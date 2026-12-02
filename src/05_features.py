import numpy as np
import pandas as pd

def make_features(df, value_col, past_lags, future_lags, rolling_windows):
    """
    Features are constructed exclusively from observed values in the
    incomplete series. The target/current value is never used as a feature.

    Both past and future context are allowed because the task is imputation,
    not forecasting.
    """
    s = pd.Series(df["observed"].to_numpy(float), index=df.index)
    X = pd.DataFrame(index=df.index)

    for lag in past_lags:
        X[f"past_{lag}"] = s.shift(lag)

    for lag in future_lags:
        X[f"future_{lag}"] = s.shift(-lag)

    for w in rolling_windows:
        X[f"past_mean_{w}"] = s.shift(1).rolling(w, min_periods=1).mean()
        X[f"past_std_{w}"] = s.shift(1).rolling(w, min_periods=2).std()

        rev = s.shift(-1).iloc[::-1]
        X[f"future_mean_{w}"] = rev.rolling(w, min_periods=1).mean().iloc[::-1]
        X[f"future_std_{w}"] = rev.rolling(w, min_periods=2).std().iloc[::-1]

    if "timestamp" in df.columns:
        t = pd.to_datetime(df["timestamp"])
        X["hour"] = t.dt.hour.to_numpy()
        X["dayofweek"] = t.dt.dayofweek.to_numpy()
        X["dayofyear"] = t.dt.dayofyear.to_numpy()
        X["month"] = t.dt.month.to_numpy()
        X["sin_hour"] = np.sin(2 * np.pi * X["hour"] / 24.0)
        X["cos_hour"] = np.cos(2 * np.pi * X["hour"] / 24.0)
        X["sin_doy"] = np.sin(2 * np.pi * X["dayofyear"] / 365.25)
        X["cos_doy"] = np.cos(2 * np.pi * X["dayofyear"] / 365.25)

    return X.replace([np.inf, -np.inf], np.nan)

def prepare_training_examples(aligned_frames, value_col, feature_kwargs):
    X_parts, y_parts = [], []

    for aligned in aligned_frames:
        X = make_features(aligned, value_col, **feature_kwargs)
        mask = aligned["is_missing"].to_numpy(bool)

        # Only artificially missing positions are training targets.
        X_target = X.loc[mask].copy()
        y_target = aligned.loc[mask, "ground_truth"].to_numpy(float)

        X_parts.append(X_target)
        y_parts.append(y_target)

    X_all = pd.concat(X_parts, axis=0, ignore_index=True)
    y_all = np.concatenate(y_parts)

    return X_all, y_all

def prepare_evaluation_features(aligned, value_col, feature_kwargs):
    X = make_features(aligned, value_col, **feature_kwargs)
    mask = aligned["is_missing"].to_numpy(bool)
    return X.loc[mask].copy(), aligned.loc[mask, "ground_truth"].to_numpy(float), mask
