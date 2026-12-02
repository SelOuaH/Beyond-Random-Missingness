from pathlib import Path
import pandas as pd

from importlib.machinery import SourceFileLoader
cfg = SourceFileLoader("cfg", str(Path(__file__).with_name("01_config.py"))).load_module()

def load_existing_metadata():
    if not cfg.METADATA_FILE.exists():
        raise FileNotFoundError(cfg.METADATA_FILE)
    df = pd.read_csv(cfg.METADATA_FILE)
    return df

def load_validation_metadata():
    path = cfg.RESULTS_DIR / "validation" / "validation_metadata.csv"
    if not path.exists():
        return pd.DataFrame(columns=[
            "sensor", "split", "scenario", "missing_rate_pct", "seed",
            "duration_hours", "n_observations", "n_missing",
            "actual_missing_rate_pct", "file"
        ])
    return pd.read_csv(path)

def master_registry():
    existing = load_existing_metadata()
    validation = load_validation_metadata()

    if validation.empty:
        return existing.copy()

    if existing.empty:
        return validation.copy()

    return pd.concat(
        [existing, validation],
        ignore_index=True
    )

def get_train_registry(sensor):
    df = master_registry()
    return df[
        (df.sensor == sensor) &
        (df.split == "train") &
        (df.scenario == "random_training") &
        (df.missing_rate_pct.isin(cfg.TRAINING_RATES))
    ].sort_values(["missing_rate_pct", "seed"]).reset_index(drop=True)
    
    # mixed_metadata_file = (
    #     cfg.DATA_MISSING_DIR
    #     / "metadata"
    #     / "mixed_training_metadata.csv"
    # )

    # if not mixed_metadata_file.exists():
    #     raise FileNotFoundError(
    #         f"Mixed-training metadata not found:\n"
    #         f"{mixed_metadata_file}"
    #     )

    # df = pd.read_csv(mixed_metadata_file)

    # # ------------------------------------------------------------------
    # # Validate columns that actually exist in the new metadata
    # # ------------------------------------------------------------------

    # required_columns = [
    #     "sensor",
    #     "dataset_type",
    #     "requested_missing_rate_pct",
    #     "seed",
    #     "file",
    # ]

    # missing_columns = [
    #     col for col in required_columns
    #     if col not in df.columns
    # ]

    # if missing_columns:
    #     raise ValueError(
    #         "Mixed-training metadata is missing required columns:\n"
    #         + "\n".join(missing_columns)
    #     )

    # # ------------------------------------------------------------------
    # # Select sensor + same training rates as original experiment
    # # ------------------------------------------------------------------

    # result = df[
    #     (df["sensor"] == sensor)
    #     &
    #     (df["dataset_type"] == "mixed_training")
    #     &
    #     (
    #         df["requested_missing_rate_pct"]
    #         .isin(cfg.TRAINING_RATES)
    #     )
    # ].copy()

    # # ------------------------------------------------------------------
    # # Convert new metadata names to the OLD registry names
    # # ------------------------------------------------------------------

    # result = result.rename(
    #     columns={
    #         "requested_missing_rate_pct": "missing_rate_pct",
    #         "seed": "seed",
    #     }
    # )

    # # ------------------------------------------------------------------
    # # Add the two registry fields that existed conceptually before
    # # ------------------------------------------------------------------

    # result["split"] = "train"
    # result["scenario"] = "mixed_training"

    # # ------------------------------------------------------------------
    # # Same ordering as old function
    # # ------------------------------------------------------------------

    # result = (
    #     result
    #     .sort_values(
    #         ["missing_rate_pct", "seed"]
    #     )
    #     .reset_index(drop=True)
    # )

    # return result

def get_validation_registry(sensor):
    df = master_registry()
    return df[
        (df.sensor == sensor) &
        (df.split == "validation") &
        (df.scenario == "random_validation")
    ].sort_values(["missing_rate_pct", "seed"]).reset_index(drop=True)

def get_test_registry(sensor):
    df = master_registry()
    return df[
        (df.sensor == sensor) &
        (df.split == "test") &
        (df.scenario.isin(cfg.TEST_SCENARIOS)) &
        (df.missing_rate_pct.isin(cfg.TEST_RATES))
    ].sort_values(["scenario", "missing_rate_pct", "seed"]).reset_index(drop=True)

def validate_registry():
    df = master_registry()
    errors = []

    # Existing train files
    for sensor in cfg.SENSORS:
        tr = get_train_registry(sensor)
        if len(tr) != 36 // 3:
            pass  # handled below per sensor: expected 12
        if len(tr) != 12:
            errors.append(f"{sensor}: expected 12 training files, found {len(tr)}")

        te = get_test_registry(sensor)
        if len(te) != 90:
            errors.append(f"{sensor}: expected 90 test files, found {len(te)}")

        for _, row in pd.concat([tr, te]).iterrows():
            if not Path(row["file"]).exists():
                errors.append(f"Missing file: {row['file']}")

    if errors:
        raise RuntimeError("\n".join(errors))

    return True
