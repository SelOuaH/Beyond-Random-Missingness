# -*- coding: utf-8 -*-
"""
Created on Wed Aug 19 23:03:53 2026

@author: SelOua
"""

import pandas as pd
from pathlib import Path

# ============================================================
# PATHS
# ============================================================

RESULTS_DIR = Path(
    r"D:\PhD_2021_\Editings\Conf 2026\NZ\results_imputation"
)

INPUT_FILE = (
    RESULTS_DIR
    / "summaries"
    / "all_models_mean_std.csv"
)

OUTPUT_DIR = RESULTS_DIR / "summaries"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

EXPECTED_MODELS = [
    "XGBoost",
    "LinearInterpolation",
    "LOCF",
    "BRITS",
    "SAITS",
    "CSDI",
]

EXPECTED_SENSORS = [
    "Temperature",
    "Humidity",
    "Weight",
]

EXPECTED_SCENARIOS = [
    "random",
    "periodic",
    "block",
    "sensor_dropout",
    "mixed",
]

EXPECTED_RATES = [
    5.0,
    10.0,
    20.0,
    30.0,
    40.0,
    50.0,
]

GROUP_COLS = [
    "sensor",
    "scenario",
    "requested_missing_rate_pct",
]


# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("=" * 80)
print("RATE-SPECIFIC WINNER ANALYSIS")
print("=" * 80)

print(f"\nInput: {INPUT_FILE}")
print(f"Rows : {len(df)}")

print("\nModels:")
print(sorted(df["model"].unique()))

print("\nSensors:")
print(sorted(df["sensor"].unique()))

print("\nScenarios:")
print(sorted(df["scenario"].unique()))

print("\nRates:")
print(sorted(df["requested_missing_rate_pct"].unique()))


# ============================================================
# VALIDATION
# ============================================================

required_columns = GROUP_COLS + [
    "model",
    "MAE_mean",
    "RMSE_mean",
    "sMAPE_mean",
    "R2_mean",
    "TA_mean",
]

# Some previous files may still call TA "Accuracy".
if "TA_mean" not in df.columns:
    if "Accuracy_mean" in df.columns:
        print(
            "\nTA_mean not found. Using Accuracy_mean as TA_mean "
            "because the benchmark stores tolerance accuracy "
            "under the Accuracy field."
        )
        df["TA_mean"] = df["Accuracy_mean"]
    else:
        raise ValueError(
            "Neither TA_mean nor Accuracy_mean exists in the summary."
        )

missing_cols = [
    c for c in required_columns
    if c not in df.columns
]

if missing_cols:
    raise ValueError(
        "Missing required columns:\n"
        + "\n".join(missing_cols)
    )


# Check model coverage for every experimental condition
coverage = (
    df.groupby(GROUP_COLS)["model"]
    .nunique()
)

bad_coverage = coverage[
    coverage != len(EXPECTED_MODELS)
]

if len(bad_coverage) > 0:
    print("\nWARNING: Some conditions do not contain all six models:")
    print(bad_coverage)
else:
    print(
        "\nCoverage check passed: "
        "all conditions contain all six models."
    )


expected_conditions = (
    len(EXPECTED_SENSORS)
    * len(EXPECTED_SCENARIOS)
    * len(EXPECTED_RATES)
)

actual_conditions = df[GROUP_COLS].drop_duplicates().shape[0]

print(f"\nExpected conditions: {expected_conditions}")
print(f"Actual conditions  : {actual_conditions}")

if actual_conditions != expected_conditions:
    raise ValueError(
        "Unexpected number of experimental conditions."
    )


# ============================================================
# FUNCTION: FIND WINNER
# ============================================================

def find_winners(data, metric, higher_is_better=False):
    """
    Find the best model for each sensor × scenario × rate.

    Ties are retained if two models have exactly the same
    mean metric value.
    """

    rows = []

    for keys, group in data.groupby(GROUP_COLS):

        valid = group.dropna(subset=[metric]).copy()

        if valid.empty:
            continue

        if higher_is_better:
            best_value = valid[metric].max()
        else:
            best_value = valid[metric].min()

        winners = valid[
            valid[metric] == best_value
        ]

        for _, winner in winners.iterrows():

            row = {
                "sensor": keys[0],
                "scenario": keys[1],
                "requested_missing_rate_pct": keys[2],
                "metric": metric,
                "winner": winner["model"],
                "best_value": best_value,
            }

            rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# PRIMARY ANALYSIS: MAE
# ============================================================

mae_winners = find_winners(
    df,
    metric="MAE_mean",
    higher_is_better=False,
)

mae_file = OUTPUT_DIR / "winner_by_condition_MAE.csv"
mae_winners.to_csv(mae_file, index=False)

print("\n" + "=" * 80)
print("MAE WINNERS")
print("=" * 80)

print(f"\nSaved:\n{mae_file}")


# ============================================================
# COUNT MAE WINS
# ============================================================

mae_counts = (
    mae_winners["winner"]
    .value_counts()
    .reindex(EXPECTED_MODELS, fill_value=0)
    .rename_axis("model")
    .reset_index(name="n_wins")
)

mae_counts["win_pct"] = (
    100.0
    * mae_counts["n_wins"]
    / expected_conditions
)

mae_counts_file = (
    OUTPUT_DIR
    / "winner_counts_MAE.csv"
)

mae_counts.to_csv(
    mae_counts_file,
    index=False,
)

print("\nMAE winner counts:")
print(mae_counts.to_string(index=False))


# ============================================================
# MAE WINS BY SENSOR
# ============================================================

wins_by_sensor = (
    mae_winners
    .groupby(["sensor", "winner"])
    .size()
    .unstack(fill_value=0)
    .reindex(
        index=EXPECTED_SENSORS,
        columns=EXPECTED_MODELS,
        fill_value=0,
    )
)

wins_by_sensor_file = (
    OUTPUT_DIR
    / "winner_counts_MAE_by_sensor.csv"
)

wins_by_sensor.to_csv(wins_by_sensor_file)

print("\n" + "=" * 80)
print("MAE WINS BY SENSOR")
print("=" * 80)

print(wins_by_sensor)


# ============================================================
# MAE WINS BY SCENARIO
# ============================================================

wins_by_scenario = (
    mae_winners
    .groupby(["scenario", "winner"])
    .size()
    .unstack(fill_value=0)
    .reindex(
        index=EXPECTED_SCENARIOS,
        columns=EXPECTED_MODELS,
        fill_value=0,
    )
)

wins_by_scenario_file = (
    OUTPUT_DIR
    / "winner_counts_MAE_by_scenario.csv"
)

wins_by_scenario.to_csv(
    wins_by_scenario_file
)

print("\n" + "=" * 80)
print("MAE WINS BY SCENARIO")
print("=" * 80)

print(wins_by_scenario)


# ============================================================
# MAE WINS BY MISSINGNESS RATE
# ============================================================

wins_by_rate = (
    mae_winners
    .groupby(
        [
            "requested_missing_rate_pct",
            "winner",
        ]
    )
    .size()
    .unstack(fill_value=0)
    .reindex(
        index=EXPECTED_RATES,
        columns=EXPECTED_MODELS,
        fill_value=0,
    )
)

wins_by_rate_file = (
    OUTPUT_DIR
    / "winner_counts_MAE_by_rate.csv"
)

wins_by_rate.to_csv(
    wins_by_rate_file
)

print("\n" + "=" * 80)
print("MAE WINS BY MISSINGNESS RATE")
print("=" * 80)

print(wins_by_rate)


# ============================================================
# OTHER METRICS
# ============================================================

metric_settings = {
    "MAE_mean": False,
    "RMSE_mean": False,
    "sMAPE_mean": False,
    "R2_mean": True,
    "TA_mean": True,
}

all_metric_winners = []

for metric, higher_is_better in metric_settings.items():

    winners = find_winners(
        df,
        metric=metric,
        higher_is_better=higher_is_better,
    )

    all_metric_winners.append(winners)


all_metric_winners = pd.concat(
    all_metric_winners,
    ignore_index=True,
)

all_metric_file = (
    OUTPUT_DIR
    / "winner_by_condition_all_metrics.csv"
)

all_metric_winners.to_csv(
    all_metric_file,
    index=False,
)


# ============================================================
# COUNT WINS FOR EACH METRIC
# ============================================================

metric_win_counts = (
    all_metric_winners
    .groupby(["metric", "winner"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=EXPECTED_MODELS, fill_value=0)
)

metric_counts_file = (
    OUTPUT_DIR
    / "winner_counts_all_metrics.csv"
)

metric_win_counts.to_csv(
    metric_counts_file
)

print("\n" + "=" * 80)
print("WINNER COUNTS FOR ALL METRICS")
print("=" * 80)

print(metric_win_counts)


# ============================================================
# FIND CONDITIONS WHERE LINEAR INTERPOLATION DOES NOT WIN MAE
# ============================================================

non_linear_wins = mae_winners[
    mae_winners["winner"]
    != "LinearInterpolation"
].copy()

non_linear_file = (
    OUTPUT_DIR
    / "MAE_conditions_not_won_by_linear_interpolation.csv"
)

non_linear_wins.to_csv(
    non_linear_file,
    index=False,
)

print("\n" + "=" * 80)
print("MAE CONDITIONS NOT WON BY LINEAR INTERPOLATION")
print("=" * 80)

if non_linear_wins.empty:
    print(
        "\nLinear Interpolation wins all "
        f"{expected_conditions} MAE conditions."
    )
else:
    print(
        non_linear_wins.to_string(index=False)
    )


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 80)
print("ANALYSIS COMPLETED")
print("=" * 80)

print("\nFiles created:")

for path in [
    mae_file,
    mae_counts_file,
    wins_by_sensor_file,
    wins_by_scenario_file,
    wins_by_rate_file,
    all_metric_file,
    metric_counts_file,
    non_linear_file,
]:
    print(path)