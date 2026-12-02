"""
Hyperparameter tuning:
- one sensor at a time
- training examples come only from the fixed random-training files
- validation examples come only from fixed validation files
- selection criterion: mean validation MAE across all validation rates/seeds
- no final test file is touched
"""

from pathlib import Path
import json
import pandas as pd
import numpy as np

from importlib.machinery import SourceFileLoader
cfg = SourceFileLoader("cfg", str(Path(__file__).with_name("01_config.py"))).load_module()
from importlib.machinery import SourceFileLoader as Loader
registry = Loader("registry", str(Path(__file__).with_name("03_metadata_registry.py"))).load_module()
data = Loader("data", str(Path(__file__).with_name("04_data.py"))).load_module()
features = Loader("features", str(Path(__file__).with_name("05_features.py"))).load_module()
xgbmod = Loader("xgbmod", str(Path(__file__).with_name("07_xgboost.py"))).load_module()

FEATURE_KWARGS = {
    "past_lags": cfg.PAST_LAGS,
    "future_lags": cfg.FUTURE_LAGS,
    "rolling_windows": cfg.ROLLING_WINDOWS,
}

# def build_examples(sensor, rows):
#     value_col = cfg.SENSORS[sensor]["value_column"]
#     complete_train = data.read_series(cfg.SENSORS[sensor]["complete_train"], value_col)
#     data.assert_no_original_missing(complete_train, value_col, "complete train")

#     frames = []
#     for _, row in rows.iterrows():
#         incomplete = data.read_series(row["file"], value_col)
#         aligned = data.align_incomplete_to_complete(complete_train, incomplete, value_col)
#         frames.append(aligned)

#     return features.prepare_training_examples(frames, value_col, FEATURE_KWARGS)


def build_examples(sensor, rows, split):
    value_col = cfg.SENSORS[sensor]["value_column"]

    reference_path = cfg.SENSORS[sensor][f"complete_{split}"]

    complete = data.read_series(
        reference_path, value_col
    )

    data.assert_no_original_missing(
        complete, value_col, f"complete {split}"
    )

    frames = []

    for _, row in rows.iterrows():
        incomplete = data.read_series(
            row["file"], value_col
        )

        # Ensure the complete and incomplete files belong
        # to exactly the same chronological subset.
        if len(complete) != len(incomplete):
            raise ValueError(
                f"{split}: different numbers of observations"
            )

        if not complete["timestamp"].equals(
            incomplete["timestamp"]
        ):
            raise ValueError(
                f"{split}: timestamp mismatch in {row['file']}"
            )

        aligned = data.align_incomplete_to_complete(
            complete, incomplete, value_col
        )

        frames.append(aligned)

    return features.prepare_training_examples(
        frames, value_col, FEATURE_KWARGS
    )

def tune_sensor(sensor):
    train_rows = registry.get_train_registry(sensor)
    val_rows = registry.get_validation_registry(sensor)

    if len(val_rows) == 0:
        raise RuntimeError(
            "Validation files do not exist. Run 02_prepare_validation.py first."
        )

    X_train, y_train = build_examples(sensor, train_rows, "train")
    X_val, y_val = build_examples(sensor, val_rows, "validation")
    
    print(
        f"{sensor}: training targets={len(y_train)}, "
        f"validation targets={len(y_val)}"
    )
    
    if len(y_train) == 0 or len(y_val) == 0:
        raise RuntimeError(
            f"{sensor}: empty training or validation targets"
        )

    results = []
    for trial, params in enumerate(xgbmod.sample_configs(cfg.N_XGB_TRIALS, seed=cfg.MISSINGNESS_SEEDS[0]), start=1):
        model = xgbmod.XGBImputer(params, seed=cfg.MISSINGNESS_SEEDS[0])
        train_seconds = model.fit(X_train, y_train, X_val, y_val)
        pred = model.predict(X_val)

        mae = float(np.mean(np.abs(pred - y_val)))
        rmse = float(np.sqrt(np.mean((pred - y_val) ** 2)))

        results.append({
            "sensor": sensor,
            "trial": trial,
            "validation_MAE": mae,
            "validation_RMSE": rmse,
            "train_seconds": train_seconds,
            "params_json": json.dumps(params, sort_keys=True),
        })

        print(f"{sensor} | trial {trial:02d} | MAE={mae:.6f}")

    result_df = pd.DataFrame(results).sort_values("validation_MAE")
    out = cfg.RESULTS_DIR / "tuning" / f"xgboost_{sensor.lower()}_tuning.csv"
    result_df.to_csv(out, index=False)

    best = result_df.iloc[0]
    best_params = json.loads(best["params_json"])
    best_path = cfg.RESULTS_DIR / "tuning" / f"xgboost_{sensor.lower()}_best.json"
    best_path.write_text(
        json.dumps({
            "sensor": sensor,
            "selection_metric": "validation_MAE",
            "best_validation_MAE": float(best["validation_MAE"]),
            "params": best_params,
        }, indent=2),
        encoding="utf-8"
    )

    print(f"BEST {sensor}: MAE={best['validation_MAE']:.6f}")
    print(f"Saved: {best_path}")

def main():
    for sensor in cfg.SENSORS:
        tune_sensor(sensor)

if __name__ == "__main__":
    main()
