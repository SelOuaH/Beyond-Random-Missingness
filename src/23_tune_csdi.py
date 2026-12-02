"""
Hyperparameter tuning for CSDI.
Uses the original fixed random-training files and fixed validation benchmark.
Selection criterion: missing-only validation MAE.
"""

from pathlib import Path
import json
import time
import pandas as pd
from importlib.machinery import SourceFileLoader as Loader

cfg = Loader("cfg", str(Path(__file__).with_name("01_config.py"))).load_module()
seq = Loader("seq", str(Path(__file__).with_name("15_sequence_data.py"))).load_module()
mod = Loader("modelmod", str(Path(__file__).with_name("18_csdi.py"))).load_module()

TUNING_SEED = 42

def tune_sensor(sensor):
    n_steps, _ = seq.get_sequence_spec(sensor)
    train_set, scaler = seq.build_training_set(sensor)
    val_set = seq.build_validation_set(sensor, scaler)

    results = []

    for trial, params in enumerate(mod.candidate_configs(), start=1):
        model_dir = cfg.RESULTS_DIR / "models" / "CSDI" / "tuning" / sensor / f"trial_{trial:02d}"
        model_dir.mkdir(parents=True, exist_ok=True)

        model = mod.build_model(
            n_steps=n_steps,
            params=params,
            seed=TUNING_SEED,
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

        val_mae = seq.validation_mae(
            model,
            sensor,
            scaler,
            n_sampling_times=getattr(mod, 'TUNE_SAMPLING_TIMES', 1),
        )

        results.append({
            "sensor": sensor,
            "model": "CSDI",
            "trial": trial,
            "validation_MAE": val_mae,
            "train_seconds": train_seconds,
            "params_json": json.dumps(params, sort_keys=True),
            "n_steps": n_steps,
        })

        print(f"{sensor} | CSDI | trial {trial:02d} | MAE={val_mae:.6f}")

    result_df = pd.DataFrame(results).sort_values("validation_MAE").reset_index(drop=True)

    tuning_dir = cfg.RESULTS_DIR / "tuning"
    tuning_dir.mkdir(parents=True, exist_ok=True)

    result_df.to_csv(
        tuning_dir / f"csdi_{sensor.lower()}_tuning.csv",
        index=False,
    )

    best = result_df.iloc[0]
    best_path = tuning_dir / f"csdi_{sensor.lower()}_best.json"

    best_path.write_text(
        json.dumps({
            "sensor": sensor,
            "model": "CSDI",
            "selection_metric": "validation_MAE",
            "best_validation_MAE": float(best["validation_MAE"]),
            "params": json.loads(best["params_json"]),
            "n_steps": int(best["n_steps"]),
        }, indent=2),
        encoding="utf-8",
    )

    print(f"BEST {sensor} CSDI: MAE={best['validation_MAE']:.6f}")
    print(f"Saved: {best_path}")

def main():
    for sensor in cfg.SENSORS:
        tune_sensor(sensor)

if __name__ == "__main__":
    main()
