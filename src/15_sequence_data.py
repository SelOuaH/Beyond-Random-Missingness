"""
Shared sequence-data adapter for BRITS, SAITS, and CSDI.

Keeps the existing benchmark protocol unchanged:
- fixed random-training CSVs from 03_metadata_registry.py;
- fixed validation CSVs;
- fixed test CSVs;
- evaluation only at artificially missing positions.

Deep models receive arrays shaped [n_samples, n_steps, n_features].
"""

import numpy as np
import pandas as pd
from pathlib import Path
from importlib.machinery import SourceFileLoader as Loader

cfg = Loader("cfg", str(Path(__file__).with_name("01_config.py"))).load_module()
registry = Loader("registry", str(Path(__file__).with_name("03_metadata_registry.py"))).load_module()
data = Loader("data", str(Path(__file__).with_name("04_data.py"))).load_module()

SEQUENCE_STEPS = {
    "Temperature": 336,
    "Humidity": 56,
    "Weight": 56,
}

SEQUENCE_STRIDES = {
    "Temperature": 168,
    "Humidity": 28,
    "Weight": 28,
}


class SensorStandardizer:
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, arrays):
        values = []
        for x in arrays:
            a = np.asarray(x, dtype=float).reshape(-1)
            a = a[np.isfinite(a)]
            if len(a):
                values.append(a)

        if not values:
            raise ValueError("Cannot fit standardizer: no finite training values.")

        v = np.concatenate(values)
        self.mean_ = float(np.mean(v))
        self.std_ = float(np.std(v, ddof=0))

        if not np.isfinite(self.std_) or self.std_ < 1e-12:
            self.std_ = 1.0

        return self

    def transform(self, x):
        return (np.asarray(x, dtype=float) - self.mean_) / self.std_

    def inverse_transform(self, x):
        return np.asarray(x, dtype=float) * self.std_ + self.mean_


def get_sequence_spec(sensor):
    if sensor not in SEQUENCE_STEPS:
        raise KeyError(f"No sequence configuration for sensor: {sensor}")
    return SEQUENCE_STEPS[sensor], SEQUENCE_STRIDES[sensor]


def _window_starts(n, n_steps, stride):
    if n <= 0:
        raise ValueError("Series is empty.")
    if n <= n_steps:
        return [0]

    starts = list(range(0, n - n_steps + 1, stride))
    last = n - n_steps
    if starts[-1] != last:
        starts.append(last)
    return starts


def _pad_1d(x, n_steps):
    x = np.asarray(x, dtype=float).reshape(-1)
    valid_len = len(x)

    if valid_len >= n_steps:
        return x[:n_steps], n_steps

    out = np.full(n_steps, np.nan, dtype=float)
    out[:valid_len] = x
    return out, valid_len


def make_windows(values, n_steps, stride):
    values = np.asarray(values, dtype=float).reshape(-1)
    starts = _window_starts(len(values), n_steps, stride)

    windows = []
    valid_lengths = []

    for start in starts:
        segment = values[start:start + n_steps]
        padded, valid_len = _pad_1d(segment, n_steps)
        windows.append(padded[:, None])
        valid_lengths.append(valid_len)

    return (
        np.stack(windows).astype(np.float32),
        np.asarray(starts, dtype=int),
        np.asarray(valid_lengths, dtype=int),
    )


def load_training_series(sensor):
    spec = cfg.SENSORS[sensor]
    value_col = spec["value_column"]
    rows = registry.get_train_registry(sensor)

    if len(rows) == 0:
        raise RuntimeError(f"{sensor}: no training files found.")

    series = []
    for _, row in rows.iterrows():
        df = data.read_series(row["file"], value_col)
        series.append(df[value_col].to_numpy(float))

    return rows, series


def fit_training_standardizer(sensor):
    _, series = load_training_series(sensor)
    return SensorStandardizer().fit(series)


def build_training_set(sensor, standardizer=None):
    if standardizer is None:
        standardizer = fit_training_standardizer(sensor)

    n_steps, stride = get_sequence_spec(sensor)
    _, series = load_training_series(sensor)

    parts = []
    for values in series:
        X, _, _ = make_windows(
            standardizer.transform(values),
            n_steps,
            stride,
        )
        parts.append(X)

    return {"X": np.concatenate(parts, axis=0)}, standardizer


def build_validation_set(sensor, standardizer):
    spec = cfg.SENSORS[sensor]
    value_col = spec["value_column"]

    complete = data.read_series(spec["complete_validation"], value_col)
    rows = registry.get_validation_registry(sensor)

    if len(rows) == 0:
        raise RuntimeError(
            "Validation registry is empty. Run 02_prepare_validation.py first."
        )

    n_steps, stride = get_sequence_spec(sensor)
    X_parts = []
    X_ori_parts = []

    for _, row in rows.iterrows():
        incomplete = data.read_series(row["file"], value_col)

        aligned = data.align_incomplete_to_complete(
            complete, incomplete, value_col
        )

        observed = aligned["observed"].to_numpy(float)
        truth = aligned["ground_truth"].to_numpy(float)

        X, starts, valid = make_windows(
            standardizer.transform(observed),
            n_steps,
            stride,
        )
        X_ori, starts2, valid2 = make_windows(
            standardizer.transform(truth),
            n_steps,
            stride,
        )

        if not (
            np.array_equal(starts, starts2)
            and np.array_equal(valid, valid2)
        ):
            raise RuntimeError("Validation window alignment failed.")

        X_parts.append(X)
        X_ori_parts.append(X_ori)

    return {
        "X": np.concatenate(X_parts, axis=0),
        "X_ori": np.concatenate(X_ori_parts, axis=0),
    }


def _normalise_imputation_shape(imputed, expected_n_windows):
    arr = np.asarray(imputed, dtype=float)

    if arr.ndim == 3 and arr.shape[0] == expected_n_windows:
        return arr

    if arr.ndim == 4:
        # [N,S,T,F] or [S,N,T,F]
        if arr.shape[0] == expected_n_windows:
            return np.median(arr, axis=1)
        if arr.shape[1] == expected_n_windows:
            return np.median(arr, axis=0)

    raise ValueError(f"Unexpected imputation output shape: {arr.shape}")


def impute_full_series(
    model,
    incomplete_df,
    value_col,
    standardizer,
    sensor,
    n_sampling_times=1,
):
    n_steps, stride = get_sequence_spec(sensor)

    observed = incomplete_df[value_col].to_numpy(float)
    scaled = standardizer.transform(observed)

    X, starts, valid_lengths = make_windows(
        scaled,
        n_steps,
        stride,
    )

    test_set = {"X": X}

    try:
        imputed = model.impute(
            test_set,
            n_sampling_times=n_sampling_times,
        )
    except TypeError:
        imputed = model.impute(test_set)

    imputed = _normalise_imputation_shape(
        imputed,
        expected_n_windows=len(X),
    )

    accum = np.zeros(len(observed), dtype=float)
    count = np.zeros(len(observed), dtype=int)

    for k, start in enumerate(starts):
        valid_len = int(valid_lengths[k])
        pred = imputed[k, :valid_len, 0]
        idx = np.arange(start, start + valid_len)

        finite = np.isfinite(pred)
        accum[idx[finite]] += pred[finite]
        count[idx[finite]] += 1

    reconstructed_scaled = np.full(len(observed), np.nan, dtype=float)
    available = count > 0
    reconstructed_scaled[available] = accum[available] / count[available]

    reconstructed = standardizer.inverse_transform(reconstructed_scaled)

    output = observed.copy()
    missing = ~np.isfinite(observed)
    output[missing] = reconstructed[missing]

    bad = missing & ~np.isfinite(output)
    if np.any(bad):
        raise RuntimeError(
            f"Model failed to reconstruct {int(np.sum(bad))} missing positions."
        )

    return output


def validation_mae(model, sensor, standardizer, n_sampling_times=1):
    spec = cfg.SENSORS[sensor]
    value_col = spec["value_column"]

    complete = data.read_series(spec["complete_validation"], value_col)
    scores = []

    for _, row in registry.get_validation_registry(sensor).iterrows():
        incomplete = data.read_series(row["file"], value_col)

        aligned = data.align_incomplete_to_complete(
            complete, incomplete, value_col
        )

        pred_all = impute_full_series(
            model,
            incomplete,
            value_col,
            standardizer,
            sensor,
            n_sampling_times=n_sampling_times,
        )

        mask = aligned["is_missing"].to_numpy(bool)
        y_true = aligned.loc[mask, "ground_truth"].to_numpy(float)
        y_pred = pred_all[mask]

        scores.append(float(np.mean(np.abs(y_pred - y_true))))

    return float(np.mean(scores))


def prepare_test_case(sensor, meta_row):
    spec = cfg.SENSORS[sensor]
    value_col = spec["value_column"]

    complete = data.read_series(spec["complete_test"], value_col)
    incomplete = data.read_series(meta_row["file"], value_col)

    aligned = data.align_incomplete_to_complete(
        complete, incomplete, value_col
    )

    mask = aligned["is_missing"].to_numpy(bool)

    if not mask.any():
        raise RuntimeError(
            f"No missing values detected in {meta_row['file']}"
        )

    return incomplete, aligned, mask
