"""
Final XGBoost benchmark.

Protocol:
1. Hyperparameters are selected once per sensor from validation.
2. The selected configuration is fixed.
3. Five independent model seeds are used.
4. Every fixed test file is evaluated.
5. Metrics are computed ONLY on positions that are missing in that test file.
6. Predictions and aligned ground truth are saved for reproducibility.
"""

from pathlib import Path
import json
import pandas as pd
import numpy as np

from importlib.machinery import SourceFileLoader as Loader
cfg = Loader("cfg", str(Path(__file__).with_name("01_config.py"))).load_module()
registry = Loader("registry", str(Path(__file__).with_name("03_metadata_registry.py"))).load_module()
data = Loader("data", str(Path(__file__).with_name("04_data.py"))).load_module()
features = Loader("features", str(Path(__file__).with_name("05_features.py"))).load_module()
metrics = Loader("metrics", str(Path(__file__).with_name("06_metrics.py"))).load_module()
xgbmod = Loader("xgbmod", str(Path(__file__).with_name("07_xgboost.py"))).load_module()
plots = Loader("plots", str(Path(__file__).with_name("10_plots.py"))).load_module()

FEATURE_KWARGS = {
    "past_lags": cfg.PAST_LAGS,
    "future_lags": cfg.FUTURE_LAGS,
    "rolling_windows": cfg.ROLLING_WINDOWS,
}

def load_best(sensor):
    path = cfg.RESULTS_DIR / "tuning" / f"xgboost_{sensor.lower()}_best.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run 08_tune_xgboost.py first."
        )
    return json.loads(path.read_text(encoding="utf-8"))

def run_sensor(sensor):
    spec = cfg.SENSORS[sensor]
    value_col = spec["value_column"]

    complete_train = data.read_series(spec["complete_train"], value_col)
    complete_test = data.read_series(spec["complete_test"], value_col)
    data.assert_no_original_missing(complete_train, value_col, "complete train")
    data.assert_no_original_missing(complete_test, value_col, "complete test")

    tolerance = data.calculate_tolerance(
        complete_train, value_col, cfg.TOLERANCE_RATIO
    )

    best = load_best(sensor)
    params = best["params"]

    test_rows = registry.get_test_registry(sensor)
    all_metrics = []

    for train_seed in cfg.TRAINING_SEEDS:
        # Rebuild the training examples for each run, keeping the fixed
        # random-training files unchanged.
        train_rows = registry.get_train_registry(sensor)
        train_frames = []
        for _, row in train_rows.iterrows():
            incomplete = data.read_series(row["file"], value_col)
            train_frames.append(
                data.align_incomplete_to_complete(
                    complete_train, incomplete, value_col
                )
            )

        X_train, y_train = features.prepare_training_examples(
            train_frames, value_col, FEATURE_KWARGS
        )

        # Fixed validation examples are used for early stopping only.
        val_rows = registry.get_validation_registry(sensor)
        val_frames = []
        for _, row in val_rows.iterrows():
            incomplete = data.read_series(row["file"], value_col)
            val_frames.append(
                data.align_incomplete_to_complete(
                    data.read_series(spec["complete_validation"], value_col),
                    incomplete,
                    value_col
                )
            )
        X_val, y_val = features.prepare_training_examples(
            val_frames, value_col, FEATURE_KWARGS
        )

        model = xgbmod.XGBImputer(params, seed=train_seed)
        train_seconds = model.fit(X_train, y_train, X_val, y_val)

        for _, row in test_rows.iterrows():
            incomplete = data.read_series(row["file"], value_col)
            aligned = data.align_incomplete_to_complete(
                complete_test, incomplete, value_col
            )

            X_test, y_true, mask = features.prepare_evaluation_features(
                aligned, value_col, FEATURE_KWARGS
            )
            if len(y_true) == 0:
                raise RuntimeError(f"No missing values detected in {row['file']}")

            y_pred = model.predict(X_test)

            m = metrics.compute_metrics(y_true, y_pred, tolerance)
            record = {
                "sensor": sensor,
                "model": "XGBoost",
                "training_seed": train_seed,
                "missingness_seed": int(row["seed"]),
                "scenario": row["scenario"],
                "requested_missing_rate_pct": float(row["missing_rate_pct"]),
                "actual_missing_rate_pct": float(row["actual_missing_rate_pct"]),
                "n_missing": int(len(y_true)),
                "tolerance": tolerance,
                "train_seconds": train_seconds,
                "test_file": row["file"],
                **{k: v for k, v in m.items() if k not in ["n_missing", "tolerance"]},
            }
            all_metrics.append(record)

            # Save aligned predictions for every run and every fixed test file.
            out_dir = (
                cfg.RESULTS_DIR / "predictions" / sensor / "XGBoost" /
                row["scenario"] / f"{int(row['missing_rate_pct'])}pct" /
                f"missingness_seed_{int(row['seed'])}"
            )
            out_dir.mkdir(parents=True, exist_ok=True)

            pred_frame = aligned.copy()
            pred_frame["prediction"] = np.nan
            pred_frame.loc[mask, "prediction"] = y_pred
            pred_frame["absolute_error"] = np.nan
            pred_frame.loc[mask, "absolute_error"] = np.abs(y_pred - y_true)

            pred_frame.to_csv(
                out_dir / f"training_seed_{train_seed}_predictions.csv",
                index=False
            )

            fig_dir = (
                cfg.RESULTS_DIR / "figures" / "reconstruction" / sensor /
                "XGBoost" / row["scenario"] /
                f"{int(row['missing_rate_pct'])}pct" /
                f"missingness_seed_{int(row['seed'])}" /
                f"training_seed_{train_seed}"
            )
            plots.reconstruction_plot(
                pred_frame,
                value_col,
                fig_dir / "reconstruction_full.pdf",
                f"{sensor} — XGBoost — {row['scenario']} — {row['missing_rate_pct']}%"
            )
            plots.missing_zoom_plot(
                pred_frame,
                value_col,
                fig_dir / "reconstruction_zoom.pdf",
                f"{sensor} — XGBoost — missing-value reconstruction"
            )

        print(f"{sensor}: completed training seed {train_seed}")

    raw = pd.DataFrame(all_metrics)
    out = cfg.RESULTS_DIR / "metrics" / f"xgboost_{sensor.lower()}_raw.csv"
    raw.to_csv(out, index=False)
    return raw

def main():
    registry.validate_registry()
    frames = []
    for sensor in cfg.SENSORS:
        frames.append(run_sensor(sensor))
    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(cfg.RESULTS_DIR / "metrics" / "xgboost_all_raw.csv", index=False)
    print(f"Saved: {cfg.RESULTS_DIR / 'metrics' / 'xgboost_all_raw.csv'}")

if __name__ == "__main__":
    main()
