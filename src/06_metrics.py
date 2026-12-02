import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REGRESSION_METRICS = ["MAE", "MSE", "RMSE", "R2", "sMAPE"]
TOLERANCE_METRICS = ["Accuracy", "Precision", "Recall", "F1"]
ALL_METRICS = REGRESSION_METRICS + TOLERANCE_METRICS

def smape(y_true, y_pred, eps=1e-12):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    denom = np.maximum(np.abs(y_true) + np.abs(y_pred), eps)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom) * 100.0)

def compute_metrics(y_true, y_pred, tolerance):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)

    mse = mean_squared_error(y_true, y_pred)
    success = (np.abs(y_pred - y_true) <= tolerance)

    # In imputation there is no natural negative class for the missing target:
    # every evaluated point is a true missing value. Therefore these four
    # values represent "within-tolerance reconstruction success". Under this
    # definition they are numerically identical; they are retained only for
    # compatibility with the planned paper table and must be described as
    # tolerance-based reconstruction metrics, not conventional classification.
    success_rate = float(np.mean(success))

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else np.nan,
        "sMAPE": smape(y_true, y_pred),
        "Accuracy": success_rate,
        "Precision": success_rate,
        "Recall": success_rate,
        "F1": success_rate,
        "n_missing": int(len(y_true)),
        "tolerance": float(tolerance),
    }
