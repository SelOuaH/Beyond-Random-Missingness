"""
Final CSDI benchmark using the existing fixed train/validation/test
protocol. Metrics are computed only at missing test positions.
"""

from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from importlib.machinery import SourceFileLoader as Loader

cfg = Loader("cfg", str(Path(__file__).with_name("01_config.py"))).load_module()
registry = Loader("registry", str(Path(__file__).with_name("03_metadata_registry.py"))).load_module()
data = Loader("data", str(Path(__file__).with_name("04_data.py"))).load_module()
metrics = Loader("metrics", str(Path(__file__).with_name("06_metrics.py"))).load_module()
plots = Loader("plots", str(Path(__file__).with_name("10_plots.py"))).load_module()
seq = Loader("seq", str(Path(__file__).with_name("15_sequence_data.py"))).load_module()
mod = Loader("modelmod", str(Path(__file__).with_name("18_csdi.py"))).load_module()

def load_best(sensor):
    path = cfg.RESULTS_DIR / "tuning" / f"csdi_{sensor.lower()}_best.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run tuning first.")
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

    params = load_best(sensor)["params"]
    n_steps, _ = seq.get_sequence_spec(sensor)

    train_set, scaler = seq.build_training_set(sensor)
    val_set = seq.build_validation_set(sensor, scaler)
    test_rows = registry.get_test_registry(sensor)

    all_metrics = []

    for train_seed in cfg.TRAINING_SEEDS:
        model_dir = cfg.RESULTS_DIR / "models" / "CSDI" / sensor / f"training_seed_{train_seed}"
        model_dir.mkdir(parents=True, exist_ok=True)

        model = mod.build_model(
            n_steps=n_steps,
            params=params,
            seed=train_seed,
            saving_path=model_dir,
        )

        t0 = time.perf_counter()

        if "CSDI" == "CSDI":
            model.fit(
                train_set,
                val_set=val_set,
                n_sampling_times=getattr(mod, "TUNE_SAMPLING_TIMES", 1),
            )
        else:
            model.fit(train_set, val_set=val_set)

        train_seconds = time.perf_counter() - t0

        model.save(
            str(model_dir / f"csdi_{sensor.lower()}_seed{train_seed}"),
            overwrite=True,
        )

        for _, row in test_rows.iterrows():
            incomplete, aligned, mask = seq.prepare_test_case(sensor, row)

            pred_all = seq.impute_full_series(
                model,
                incomplete,
                value_col,
                scaler,
                sensor,
                n_sampling_times=getattr(mod, 'EVAL_SAMPLING_TIMES', 5),
            )

            y_true = aligned.loc[mask, "ground_truth"].to_numpy(float)
            y_pred = pred_all[mask]

            m = metrics.compute_metrics(y_true, y_pred, tolerance)

            all_metrics.append({
                "sensor": sensor,
                "model": "CSDI",
                "training_seed": int(train_seed),
                "missingness_seed": int(row["seed"]),
                "scenario": row["scenario"],
                "requested_missing_rate_pct": float(row["missing_rate_pct"]),
                "actual_missing_rate_pct": float(row["actual_missing_rate_pct"]),
                "n_missing": int(len(y_true)),
                "tolerance": float(tolerance),
                "train_seconds": float(train_seconds),
                "test_file": row["file"],
                **{k: v for k, v in m.items() if k not in ["n_missing", "tolerance"]},
            })

            pred_frame = aligned.copy()
            pred_frame["prediction"] = np.nan
            pred_frame.loc[mask, "prediction"] = y_pred
            pred_frame["absolute_error"] = np.nan
            pred_frame.loc[mask, "absolute_error"] = np.abs(y_pred - y_true)

            pred_dir = (
                cfg.RESULTS_DIR / "predictions" / sensor / "CSDI" /
                row["scenario"] / f"{int(row['missing_rate_pct'])}pct" /
                f"missingness_seed_{int(row['seed'])}"
            )
            pred_dir.mkdir(parents=True, exist_ok=True)
            pred_frame.to_csv(
                pred_dir / f"training_seed_{train_seed}_predictions.csv",
                index=False,
            )

            fig_dir = (
                cfg.RESULTS_DIR / "figures" / "reconstruction" / sensor /
                "CSDI" / row["scenario"] /
                f"{int(row['missing_rate_pct'])}pct" /
                f"missingness_seed_{int(row['seed'])}" /
                f"training_seed_{train_seed}"
            )

            plots.reconstruction_plot(
                pred_frame,
                value_col,
                fig_dir / "reconstruction_full.pdf",
                f"{sensor} — CSDI — {row['scenario']} — {row['missing_rate_pct']}%",
            )

            plots.missing_zoom_plot(
                pred_frame,
                value_col,
                fig_dir / "reconstruction_zoom.pdf",
                f"{sensor} — CSDI — missing-value reconstruction",
            )

        print(f"{sensor}: completed CSDI training seed {train_seed}")

    raw = pd.DataFrame(all_metrics)
    raw.to_csv(
        cfg.RESULTS_DIR / "metrics" / f"csdi_{sensor.lower()}_raw.csv",
        index=False,
    )
    return raw

def main():
    registry.validate_registry()

    frames = [run_sensor(sensor) for sensor in cfg.SENSORS]
    raw = pd.concat(frames, ignore_index=True)

    output = cfg.RESULTS_DIR / "metrics" / "csdi_all_raw.csv"
    raw.to_csv(output, index=False)

    print(f"Saved: {output}")
    print(f"Rows: {len(raw):,}")

if __name__ == "__main__":
    main()
