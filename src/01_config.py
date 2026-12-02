from pathlib import Path

# ============================================================
# HOBOS Schwartau 2018 - Imputation Benchmark Configuration
# ============================================================

DATA_DIR = Path(r"D:\PhD_2021_\Editings\Conf 2026\NZ")
DATA_MISSING_DIR = DATA_DIR / "dataMissing"
METADATA_FILE = DATA_MISSING_DIR / "missingness_metadata.csv"

RESULTS_DIR = DATA_DIR / "results_imputation_camRdy"
VALIDATION_DIR = DATA_MISSING_DIR  # fixed validation files are stored here

SENSORS = {
    "Temperature": {
        "value_column": "temperature",
        "original_file": DATA_DIR / "T_2018.csv",
        "complete_train": DATA_MISSING_DIR / "Temperature" / "complete" / "temperature_train_complete.csv",
        "complete_validation": DATA_MISSING_DIR / "Temperature" / "complete" / "temperature_validation_complete.csv",
        "complete_test": DATA_MISSING_DIR / "Temperature" / "complete" / "temperature_test_complete.csv",
    },
    "Humidity": {
        "value_column": "humidity",
        "original_file": DATA_DIR / "H_2018.csv",
        "complete_train": DATA_MISSING_DIR / "Humidity" / "complete" / "humidity_train_complete.csv",
        "complete_validation": DATA_MISSING_DIR / "Humidity" / "complete" / "humidity_validation_complete.csv",
        "complete_test": DATA_MISSING_DIR / "Humidity" / "complete" / "humidity_test_complete.csv",
    },
    "Weight": {
        "value_column": "weight",
        "original_file": DATA_DIR / "W_2018.csv",
        "complete_train": DATA_MISSING_DIR / "Weight" / "complete" / "weight_train_complete.csv",
        "complete_validation": DATA_MISSING_DIR / "Weight" / "complete" / "weight_validation_complete.csv",
        "complete_test": DATA_MISSING_DIR / "Weight" / "complete" / "weight_test_complete.csv",
    },
}

# Existing fixed missingness seeds in dataMissing
MISSINGNESS_SEEDS = [42, 123, 2024]

# Independent model-training seeds
TRAINING_SEEDS = [42, 123, 2024, 3407, 5678]

# Existing training rates
TRAINING_RATES = [5, 10, 20, 30]

# Final test rates
TEST_RATES = [5, 10, 20, 30, 40, 50]

TEST_SCENARIOS = ["random", "periodic", "block", "sensor_dropout", "mixed"]

# Fixed validation benchmark generated once by 02_prepare_validation.py.
# It is intentionally independent from the training and final test files.
VALIDATION_RATES = [5, 10, 20, 30]
VALIDATION_SCENARIOS = ["random_training"]
VALIDATION_SEEDS = [31415, 27182, 16180]

# Sensor-specific tolerance:
# epsilon_s = 0.10 * median(abs(training ground-truth values))
TOLERANCE_RATIO = 0.10

# XGBoost
N_XGB_TRIALS = 20
EARLY_STOPPING_ROUNDS = 50
N_JOBS = -1

# Temporal feature window. Features use observed values only.
PAST_LAGS = (1, 2, 3, 6, 12, 24)
FUTURE_LAGS = (1, 2, 3, 6, 12, 24)
ROLLING_WINDOWS = (3, 6, 12, 24)

# Plots
FIG_FORMAT = "pdf"
FIG_DPI = 300

# Results
for p in [
    RESULTS_DIR,
    RESULTS_DIR / "validation",
    RESULTS_DIR / "tuning",
    RESULTS_DIR / "models",
    RESULTS_DIR / "predictions",
    RESULTS_DIR / "metrics",
    RESULTS_DIR / "figures",
    RESULTS_DIR / "summaries",
]:
    p.mkdir(parents=True, exist_ok=True)
