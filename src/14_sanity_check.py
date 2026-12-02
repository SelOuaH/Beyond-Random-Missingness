"""
Pre-run sanity check. This should be executed before expensive experiments.
It verifies:
- metadata structure
- expected train/test counts
- files exist
- complete splits contain no NaN
- test missingness is actually present
"""

from pathlib import Path
import pandas as pd

from importlib.machinery import SourceFileLoader as Loader
cfg = Loader("cfg", str(Path(__file__).with_name("01_config.py"))).load_module()
registry = Loader("registry", str(Path(__file__).with_name("03_metadata_registry.py"))).load_module()
data = Loader("data", str(Path(__file__).with_name("04_data.py"))).load_module()

registry.validate_registry()

for sensor, spec in cfg.SENSORS.items():
    for split in ["train", "validation", "test"]:
        path = spec[f"complete_{split}"]
        df = data.read_series(path, spec["value_column"])
        data.assert_no_original_missing(df, spec["value_column"], f"{sensor} {split}")

    test_rows = registry.get_test_registry(sensor)
    counts = test_rows.groupby("scenario").size().to_dict()
    print(f"{sensor}: test counts = {counts}")

    for _, row in test_rows.iterrows():
        incomplete = data.read_series(row["file"], spec["value_column"])
        complete = data.read_series(spec["complete_test"], spec["value_column"])
        aligned = data.align_incomplete_to_complete(
            complete, incomplete, spec["value_column"]
        )
        n = int(aligned["is_missing"].sum())
        if n != int(row["n_missing"]):
            raise RuntimeError(
                f"Metadata mismatch: {row['file']} | "
                f"metadata n_missing={row['n_missing']} | detected={n}"
            )

print("\nSANITY CHECK PASSED.")
