"""
Classical baselines on the exact same fixed test files.

No training is involved.
Only missing positions are scored.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from importlib.machinery import SourceFileLoader as Loader
cfg = Loader("cfg", str(Path(__file__).with_name("01_config.py"))).load_module()
registry = Loader("registry", str(Path(__file__).with_name("03_metadata_registry.py"))).load_module()
data = Loader("data", str(Path(__file__).with_name("04_data.py"))).load_module()
metrics = Loader("metrics", str(Path(__file__).with_name("06_metrics.py"))).load_module()
plots = Loader("plots", str(Path(__file__).with_name("10_plots.py"))).load_module()

def linear_interpolation(x):
    return pd.Series(x).interpolate(limit_direction="both").to_numpy(float)

def locf(x):
    return pd.Series(x).ffill().bfill().to_numpy(float)

def run_baseline(sensor, name, fn):
    spec = cfg.SENSORS[sensor]
    value_col = spec["value_column"]
    complete_train = data.read_series(spec["complete_train"], value_col)
    complete_test = data.read_series(spec["complete_test"], value_col)
    tolerance = data.calculate_tolerance(complete_train, value_col, cfg.TOLERANCE_RATIO)

    rows = []
    for _, meta in registry.get_test_registry(sensor).iterrows():
        incomplete = data.read_series(meta["file"], value_col)
        aligned = data.align_incomplete_to_complete(complete_test, incomplete, value_col)
        mask = aligned["is_missing"].to_numpy(bool)

        observed = aligned["observed"].to_numpy(float)
        pred_all = fn(observed)
        y_true = aligned.loc[mask, "ground_truth"].to_numpy(float)
        y_pred = pred_all[mask]

        m = metrics.compute_metrics(y_true, y_pred, tolerance)
        rows.append({
            "sensor": sensor,
            "model": name,
            "training_seed": 0,
            "missingness_seed": int(meta["seed"]),
            "scenario": meta["scenario"],
            "requested_missing_rate_pct": float(meta["missing_rate_pct"]),
            "actual_missing_rate_pct": float(meta["actual_missing_rate_pct"]),
            "test_file": meta["file"],
            **{k: v for k, v in m.items() if k not in ["n_missing", "tolerance"]},
            "n_missing": len(y_true),
            "tolerance": tolerance,
        })

        pred_frame = aligned.copy()
        pred_frame["prediction"] = np.nan
        pred_frame.loc[mask, "prediction"] = y_pred

        out_dir = (
            cfg.RESULTS_DIR / "predictions" / sensor / name /
            meta["scenario"] / f"{int(meta['missing_rate_pct'])}pct" /
            f"missingness_seed_{int(meta['seed'])}"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        pred_frame.to_csv(out_dir / "predictions.csv", index=False)

        fig_dir = (
            cfg.RESULTS_DIR / "figures" / "reconstruction" / sensor / name /
            meta["scenario"] / f"{int(meta['missing_rate_pct'])}pct"
        )
        plots.reconstruction_plot(
            pred_frame, value_col, fig_dir / "reconstruction_full.pdf",
            f"{sensor} — {name} — {meta['scenario']} — {meta['missing_rate_pct']}%"
        )

    return pd.DataFrame(rows)

def main():
    all_rows = []
    for sensor in cfg.SENSORS:
        for name, fn in [
            ("LinearInterpolation", linear_interpolation),
            ("LOCF", locf),
        ]:
            all_rows.append(run_baseline(sensor, name, fn))

    out = pd.concat(all_rows, ignore_index=True)
    out.to_csv(cfg.RESULTS_DIR / "metrics" / "baselines_raw.csv", index=False)
    print(f"Saved: {cfg.RESULTS_DIR / 'metrics' / 'baselines_raw.csv'}")

if __name__ == "__main__":
    main()
