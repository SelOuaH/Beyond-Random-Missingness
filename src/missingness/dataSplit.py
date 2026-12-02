# -*- coding: utf-8 -*-
"""
Created on Fri Aug 14 23:47:40 2026

@author: SelOua
"""

from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_DIR = Path(
    r"D:\PhD_2021_\Editings\Conf 2026\NZ"
)

OUTPUT_DIR = DATA_DIR / "dataMissing"

# Fixed seeds.
# These datasets are generated once and reused unchanged.
SEEDS = [42, 123, 2024]

# Missingness levels used for the test benchmark.
MISSING_RATES = [5, 10, 20, 30, 40, 50]

# Chronological split.
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# ============================================================
# 2. TIME-BASED DURATIONS
# ============================================================
#
# These durations are used for BLOCK and SENSOR DROPOUT.
#
# They are expressed in HOURS rather than observations.
#
# Temperature:
#   approximately hourly sampling
#
# Humidity / Weight:
#   approximately 12-hour sampling
#
# The duration therefore has a temporal interpretation
# independent of the number of observations.
# ============================================================

BLOCK_DURATIONS_HOURS = {

    "Temperature": {
        5: 6,
        10: 12,
        20: 24,
        30: 48,
        40: 72,
        50: 168
    },

    "Humidity": {
        5: 24,
        10: 48,
        20: 72,
        30: 168,
        40: 240,
        50: 336
    },

    "Weight": {
        5: 24,
        10: 48,
        20: 72,
        30: 168,
        40: 240,
        50: 336
    }
}


# ============================================================
# 3. INPUT FILES
# ============================================================

FILES = {

    "Temperature":
        DATA_DIR / "T_2018.csv",

    "Humidity":
        DATA_DIR / "H_2018.csv",

    "Weight":
        DATA_DIR / "W_2018.csv"
}


# ============================================================
# 4. MISSINGNESS SCENARIOS
# ============================================================

SCENARIOS = [
    "random",
    "block",
    "periodic",
    "sensor_dropout",
    "mixed"
]


# ============================================================
# 5. CREATE OUTPUT DIRECTORIES
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

for sensor in FILES:

    sensor_dir = OUTPUT_DIR / sensor

    (
        sensor_dir / "complete"
    ).mkdir(
        parents=True,
        exist_ok=True
    )

    (
        sensor_dir / "training"
    ).mkdir(
        parents=True,
        exist_ok=True
    )

    for scenario in SCENARIOS:

        (
            sensor_dir / scenario
        ).mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# 6. LOAD ORIGINAL DATA
# ============================================================

datasets = {}

print("\n" + "=" * 80)
print("LOADING ORIGINAL DATA")
print("=" * 80)

for sensor, filepath in FILES.items():

    if not filepath.exists():

        raise FileNotFoundError(
            f"File not found:\n{filepath}"
        )

    df = pd.read_csv(filepath)

    # --------------------------------------------------------
    # Parse timestamp explicitly
    # --------------------------------------------------------

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        format="%d-%m-%y %H:%M",
        errors="raise"
    )

    # --------------------------------------------------------
    # Sort chronologically
    # --------------------------------------------------------

    df = (
        df
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Check duplicate timestamps
    # --------------------------------------------------------

    duplicate_count = (
        df["timestamp"]
        .duplicated()
        .sum()
    )

    if duplicate_count > 0:

        raise ValueError(
            f"{sensor}: "
            f"{duplicate_count} duplicate timestamps found."
        )

    # --------------------------------------------------------
    # Identify measurement column
    # --------------------------------------------------------

    value_columns = [
        col
        for col in df.columns
        if col != "timestamp"
    ]

    if len(value_columns) != 1:

        raise ValueError(
            f"{sensor}: expected exactly one "
            f"measurement column. "
            f"Found: {value_columns}"
        )

    value_column = value_columns[0]

    # --------------------------------------------------------
    # Original missing values
    # --------------------------------------------------------

    original_missing = (
        df[value_column]
        .isna()
        .sum()
    )

    if original_missing > 0:

        raise ValueError(
            f"{sensor}: original dataset contains "
            f"{original_missing} missing values."
        )

    datasets[sensor] = {
        "data": df,
        "value_column": value_column
    }

    print(
        f"\n{sensor}"
    )

    print(
        f"Observations : {len(df)}"
    )

    print(
        f"Variable     : {value_column}"
    )

    print(
        f"Start        : "
        f"{df['timestamp'].min()}"
    )

    print(
        f"End          : "
        f"{df['timestamp'].max()}"
    )


# ============================================================
# 7. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

splits = {}

print("\n" + "=" * 80)
print("CREATING CHRONOLOGICAL SPLITS")
print("=" * 80)

for sensor, information in datasets.items():

    df = information["data"]

    n = len(df)

    train_end = int(
        n * TRAIN_RATIO
    )

    validation_end = (
        train_end +
        int(n * VAL_RATIO)
    )

    # IMPORTANT:
    # reset_index() prevents positional-index errors later.

    train_df = (
        df.iloc[:train_end]
        .copy()
        .reset_index(drop=True)
    )

    validation_df = (
        df.iloc[train_end:validation_end]
        .copy()
        .reset_index(drop=True)
    )

    test_df = (
        df.iloc[validation_end:]
        .copy()
        .reset_index(drop=True)
    )

    splits[sensor] = {

        "train": train_df,

        "validation": validation_df,

        "test": test_df
    }

    print("\n" + "-" * 80)
    print(sensor)
    print("-" * 80)

    print(
        f"Total      : {n}"
    )

    print(
        f"Training   : {len(train_df)} "
        f"({len(train_df) / n * 100:.2f}%)"
    )

    print(
        f"Validation : {len(validation_df)} "
        f"({len(validation_df) / n * 100:.2f}%)"
    )

    print(
        f"Test       : {len(test_df)} "
        f"({len(test_df) / n * 100:.2f}%)"
    )

    print(
        f"\nTrain      : "
        f"{train_df['timestamp'].min()} "
        f"→ "
        f"{train_df['timestamp'].max()}"
    )

    print(
        f"Validation : "
        f"{validation_df['timestamp'].min()} "
        f"→ "
        f"{validation_df['timestamp'].max()}"
    )

    print(
        f"Test       : "
        f"{test_df['timestamp'].min()} "
        f"→ "
        f"{test_df['timestamp'].max()}"
    )


# ============================================================
# 8. SAVE COMPLETE DATASETS
# ============================================================

print("\n" + "=" * 80)
print("SAVING COMPLETE DATASETS")
print("=" * 80)

for sensor, split_data in splits.items():

    sensor_dir = (
        OUTPUT_DIR /
        sensor /
        "complete"
    )

    for split_name in [
        "train",
        "validation",
        "test"
    ]:

        output_file = (
            sensor_dir /
            f"{sensor.lower()}_"
            f"{split_name}_complete.csv"
        )

        split_data[
            split_name
        ].to_csv(
            output_file,
            index=False
        )

        print(
            f"Saved: {output_file}"
        )


# ============================================================
# 9. RANDOM MISSINGNESS
# ============================================================

def create_random_missing(
    df,
    value_column,
    missing_rate,
    rng
):

    result = (
        df
        .copy()
        .reset_index(drop=True)
    )

    n = len(result)

    target = int(
        round(
            n *
            missing_rate /
            100
        )
    )

    if target <= 0:

        return result

    indices = rng.choice(
        n,
        size=target,
        replace=False
    )

    value_idx = (
        result.columns
        .get_loc(value_column)
    )

    # Positional assignment.
    # This avoids .loc index-label problems.
    result.iloc[
        indices,
        value_idx
    ] = np.nan

    return result


# ============================================================
# 10. PERIODIC MISSINGNESS
# ============================================================

def create_periodic_missing(
    df,
    value_column,
    missing_rate
):

    result = (
        df
        .copy()
        .reset_index(drop=True)
    )

    n = len(result)

    target = int(
        round(
            n *
            missing_rate /
            100
        )
    )

    if target <= 0:

        return result

    positions = np.linspace(
        0,
        n - 1,
        target,
        dtype=int
    )

    value_idx = (
        result.columns
        .get_loc(value_column)
    )

    result.iloc[
        positions,
        value_idx
    ] = np.nan

    return result


# ============================================================
# 11. TIME-BASED BLOCK MISSINGNESS
# ============================================================

def create_block_missing(
    df,
    value_column,
    duration_hours,
    missing_rate,
    rng
):

    result = (
        df
        .copy()
        .reset_index(drop=True)
    )

    timestamps = (
        result["timestamp"]
        .reset_index(drop=True)
    )

    n = len(result)

    target_missing = int(
        round(
            n *
            missing_rate /
            100
        )
    )

    if target_missing <= 0:

        return result

    missing = np.zeros(
        n,
        dtype=bool
    )

    max_attempts = 10000

    attempts = 0

    while (
        missing.sum() < target_missing
        and
        attempts < max_attempts
    ):

        attempts += 1

        # Random starting observation
        start_idx = int(
            rng.integers(
                0,
                n
            )
        )

        start_time = timestamps.iloc[
            start_idx
        ]

        end_time = (
            start_time +
            pd.Timedelta(
                hours=duration_hours
            )
        )

        candidate_mask = (
            (timestamps >= start_time)
            &
            (timestamps < end_time)
        )

        candidate_indices = np.where(
            candidate_mask
        )[0]

        candidate_indices = (
            candidate_indices[
                ~missing[
                    candidate_indices
                ]
            ]
        )

        if len(candidate_indices) == 0:

            continue

        remaining = (
            target_missing -
            missing.sum()
        )

        if len(candidate_indices) <= remaining:

            missing[
                candidate_indices
            ] = True

        else:

            selected = rng.choice(
                candidate_indices,
                size=remaining,
                replace=False
            )

            missing[
                selected
            ] = True

    value_idx = (
        result.columns
        .get_loc(value_column)
    )

    result.iloc[
        np.where(missing)[0],
        value_idx
    ] = np.nan

    return result


# ============================================================
# 12. SENSOR DROPOUT
# ============================================================

def create_sensor_dropout(
    df,
    value_column,
    duration_hours,
    rng
):

    result = (
        df
        .copy()
        .reset_index(drop=True)
    )

    timestamps = (
        result["timestamp"]
        .reset_index(drop=True)
    )

    n = len(result)

    if n == 0:

        return result

    # Random starting point
    start_idx = int(
        rng.integers(
            0,
            n
        )
    )

    start_time = timestamps.iloc[
        start_idx
    ]

    end_time = (
        start_time +
        pd.Timedelta(
            hours=duration_hours
        )
    )

    missing_mask = (
        (timestamps >= start_time)
        &
        (timestamps < end_time)
    )

    value_idx = (
        result.columns
        .get_loc(value_column)
    )

    result.iloc[
        np.where(missing_mask)[0],
        value_idx
    ] = np.nan

    return result


# ============================================================
# 13. MIXED MISSINGNESS
# ============================================================

def create_mixed_missing(
    df,
    value_column,
    missing_rate,
    duration_hours,
    rng
):

    result = (
        df
        .copy()
        .reset_index(drop=True)
    )

    timestamps = (
        result["timestamp"]
        .reset_index(drop=True)
    )

    n = len(result)

    target = int(
        round(
            n *
            missing_rate /
            100
        )
    )

    if target <= 0:

        return result

    missing = np.zeros(
        n,
        dtype=bool
    )

    # --------------------------------------------------------
    # Composition:
    #
    # 40% random
    # 30% block
    # 30% periodic
    # --------------------------------------------------------

    random_target = int(
        round(
            target * 0.40
        )
    )

    block_target = int(
        round(
            target * 0.30
        )
    )

    periodic_target = (
        target -
        random_target -
        block_target
    )

    # --------------------------------------------------------
    # RANDOM COMPONENT
    # --------------------------------------------------------

    if random_target > 0:

        random_indices = rng.choice(
            n,
            size=random_target,
            replace=False
        )

        missing[
            random_indices
        ] = True

    # --------------------------------------------------------
    # BLOCK COMPONENT
    # --------------------------------------------------------

    block_target_reached = 0

    block_attempts = 0

    while (
        block_target_reached < block_target
        and
        block_attempts < 10000
    ):

        block_attempts += 1

        start_idx = int(
            rng.integers(
                0,
                n
            )
        )

        start_time = timestamps.iloc[
            start_idx
        ]

        end_time = (
            start_time +
            pd.Timedelta(
                hours=duration_hours
            )
        )

        candidate_mask = (
            (timestamps >= start_time)
            &
            (timestamps < end_time)
        )

        candidate_indices = np.where(
            candidate_mask
        )[0]

        candidate_indices = (
            candidate_indices[
                ~missing[
                    candidate_indices
                ]
            ]
        )

        if len(candidate_indices) == 0:

            continue

        remaining = (
            block_target -
            block_target_reached
        )

        if len(candidate_indices) <= remaining:

            missing[
                candidate_indices
            ] = True

            block_target_reached += (
                len(candidate_indices)
            )

        else:

            selected = rng.choice(
                candidate_indices,
                size=remaining,
                replace=False
            )

            missing[
                selected
            ] = True

            block_target_reached += remaining

    # --------------------------------------------------------
    # PERIODIC COMPONENT
    # --------------------------------------------------------

    periodic_candidates = np.linspace(
        0,
        n - 1,
        max(
            periodic_target,
            1
        ),
        dtype=int
    )

    for idx in periodic_candidates:

        if (
            missing.sum()
            >= target
        ):

            break

        if not missing[idx]:

            missing[idx] = True

    # --------------------------------------------------------
    # EXACT CORRECTION
    # --------------------------------------------------------

    current = missing.sum()

    if current > target:

        selected = np.where(
            missing
        )[0]

        remove_count = (
            current -
            target
        )

        remove_indices = rng.choice(
            selected,
            size=remove_count,
            replace=False
        )

        missing[
            remove_indices
        ] = False

    elif current < target:

        available = np.where(
            ~missing
        )[0]

        add_count = (
            target -
            current
        )

        if len(available) >= add_count:

            add_indices = rng.choice(
                available,
                size=add_count,
                replace=False
            )

            missing[
                add_indices
            ] = True

    value_idx = (
        result.columns
        .get_loc(value_column)
    )

    result.iloc[
        np.where(missing)[0],
        value_idx
    ] = np.nan

    return result


# ============================================================
# 14. VERIFICATION FUNCTION
# ============================================================

def verify_dataset(
    ground_truth,
    corrupted,
    value_column,
    expected_rate
):

    ground_truth = (
        ground_truth
        .reset_index(drop=True)
    )

    corrupted = (
        corrupted
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Same number of observations
    # --------------------------------------------------------

    if len(ground_truth) != len(corrupted):

        raise ValueError(
            "Verification failed: "
            "different number of observations."
        )

    # --------------------------------------------------------
    # Same timestamps
    # --------------------------------------------------------

    if not (
        ground_truth["timestamp"]
        .equals(
            corrupted["timestamp"]
        )
    ):

        raise ValueError(
            "Verification failed: "
            "timestamps are different."
        )

    # --------------------------------------------------------
    # Ground truth must contain no missing values
    # --------------------------------------------------------

    if (
        ground_truth[value_column]
        .isna()
        .any()
    ):

        raise ValueError(
            "Verification failed: "
            "ground truth contains missing values."
        )

    # --------------------------------------------------------
    # Missing locations
    # --------------------------------------------------------

    missing_mask = (
        corrupted[value_column]
        .isna()
    )

    actual_missing = (
        missing_mask.sum()
    )

    expected_missing = int(
        round(
            len(corrupted) *
            expected_rate /
            100
        )
    )

    if actual_missing != expected_missing:

        raise ValueError(
            f"Verification failed: "
            f"expected {expected_missing} missing "
            f"values but found {actual_missing}."
        )

    # --------------------------------------------------------
    # Non-missing values MUST remain identical
    # --------------------------------------------------------

    original_values = (
        ground_truth
        .loc[
            ~missing_mask,
            value_column
        ]
        .to_numpy()
    )

    corrupted_values = (
        corrupted
        .loc[
            ~missing_mask,
            value_column
        ]
        .to_numpy()
    )

    if not np.array_equal(
        original_values,
        corrupted_values
    ):

        raise ValueError(
            "Verification failed: "
            "non-missing ground-truth values "
            "were modified."
        )

    return True


# ============================================================
# 15. METADATA
# ============================================================

metadata = []


# ============================================================
# 16. GENERATE FIXED TEST DATABASE
# ============================================================

print("\n" + "=" * 80)
print("GENERATING FIXED TEST DATABASE")
print("=" * 80)

for sensor, split_data in splits.items():

    test_df = (
        split_data["test"]
        .copy()
        .reset_index(drop=True)
    )

    value_column = (
        datasets[sensor]["value_column"]
    )

    print(
        f"\nProcessing {sensor}..."
    )

    for seed in SEEDS:

        for rate in MISSING_RATES:

            # ------------------------------------------------
            # Each scenario gets an independent RNG.
            # This makes the benchmark deterministic.
            # ------------------------------------------------

            scenario_rng = np.random.default_rng(
                seed
            )

            # =================================================
            # RANDOM
            # =================================================

            result = create_random_missing(
                test_df,
                value_column,
                rate,
                scenario_rng
            )

            verify_dataset(
                test_df,
                result,
                value_column,
                rate
            )

            output_file = (
                OUTPUT_DIR /
                sensor /
                "random" /
                f"{sensor.lower()}_"
                f"random_{rate}pct_"
                f"seed{seed}.csv"
            )

            result.to_csv(
                output_file,
                index=False
            )

            metadata.append({

                "sensor":
                    sensor,

                "split":
                    "test",

                "scenario":
                    "random",

                "missing_rate_pct":
                    rate,

                "seed":
                    seed,

                "duration_hours":
                    np.nan,

                "n_observations":
                    len(result),

                "n_missing":
                    result[
                        value_column
                    ].isna().sum(),

                "actual_missing_rate_pct":
                    (
                        result[
                            value_column
                        ].isna().mean()
                        * 100
                    ),

                "file":
                    str(output_file)
            })

            # =================================================
            # PERIODIC
            # =================================================

            result = create_periodic_missing(
                test_df,
                value_column,
                rate
            )

            verify_dataset(
                test_df,
                result,
                value_column,
                rate
            )

            output_file = (
                OUTPUT_DIR /
                sensor /
                "periodic" /
                f"{sensor.lower()}_"
                f"periodic_{rate}pct_"
                f"seed{seed}.csv"
            )

            result.to_csv(
                output_file,
                index=False
            )

            metadata.append({

                "sensor":
                    sensor,

                "split":
                    "test",

                "scenario":
                    "periodic",

                "missing_rate_pct":
                    rate,

                "seed":
                    seed,

                "duration_hours":
                    np.nan,

                "n_observations":
                    len(result),

                "n_missing":
                    result[
                        value_column
                    ].isna().sum(),

                "actual_missing_rate_pct":
                    (
                        result[
                            value_column
                        ].isna().mean()
                        * 100
                    ),

                "file":
                    str(output_file)
            })

            # =================================================
            # TIME-BASED BLOCK
            # =================================================

            duration = (
                BLOCK_DURATIONS_HOURS[
                    sensor
                ][rate]
            )

            result = create_block_missing(
                test_df,
                value_column,
                duration,
                rate,
                scenario_rng
            )

            verify_dataset(
                test_df,
                result,
                value_column,
                rate
            )

            output_file = (
                OUTPUT_DIR /
                sensor /
                "block" /
                f"{sensor.lower()}_"
                f"block_{rate}pct_"
                f"{duration}h_"
                f"seed{seed}.csv"
            )

            result.to_csv(
                output_file,
                index=False
            )

            metadata.append({

                "sensor":
                    sensor,

                "split":
                    "test",

                "scenario":
                    "block",

                "missing_rate_pct":
                    rate,

                "seed":
                    seed,

                "duration_hours":
                    duration,

                "n_observations":
                    len(result),

                "n_missing":
                    result[
                        value_column
                    ].isna().sum(),

                "actual_missing_rate_pct":
                    (
                        result[
                            value_column
                        ].isna().mean()
                        * 100
                    ),

                "file":
                    str(output_file)
            })

            # =================================================
            # SENSOR DROPOUT
            # =================================================

            result = create_sensor_dropout(
                test_df,
                value_column,
                duration,
                scenario_rng
            )

            # ------------------------------------------------
            # Dropout is duration-based, therefore its actual
            # missing percentage can differ from the nominal
            # percentage because sampling intervals are not
            # perfectly uniform.
            #
            # We therefore DO NOT verify it against "rate".
            # ------------------------------------------------

            output_file = (
                OUTPUT_DIR /
                sensor /
                "sensor_dropout" /
                f"{sensor.lower()}_"
                f"dropout_{rate}pct_"
                f"{duration}h_"
                f"seed{seed}.csv"
            )

            result.to_csv(
                output_file,
                index=False
            )

            dropout_missing = (
                result[
                    value_column
                ].isna().sum()
            )

            metadata.append({

                "sensor":
                    sensor,

                "split":
                    "test",

                "scenario":
                    "sensor_dropout",

                "missing_rate_pct":
                    rate,

                "seed":
                    seed,

                "duration_hours":
                    duration,

                "n_observations":
                    len(result),

                "n_missing":
                    dropout_missing,

                "actual_missing_rate_pct":
                    (
                        dropout_missing /
                        len(result) *
                        100
                    ),

                "file":
                    str(output_file)
            })

            # =================================================
            # MIXED
            # =================================================

            result = create_mixed_missing(
                test_df,
                value_column,
                rate,
                duration,
                scenario_rng
            )

            verify_dataset(
                test_df,
                result,
                value_column,
                rate
            )

            output_file = (
                OUTPUT_DIR /
                sensor /
                "mixed" /
                f"{sensor.lower()}_"
                f"mixed_{rate}pct_"
                f"{duration}h_"
                f"seed{seed}.csv"
            )

            result.to_csv(
                output_file,
                index=False
            )

            metadata.append({

                "sensor":
                    sensor,

                "split":
                    "test",

                "scenario":
                    "mixed",

                "missing_rate_pct":
                    rate,

                "seed":
                    seed,

                "duration_hours":
                    duration,

                "n_observations":
                    len(result),

                "n_missing":
                    result[
                        value_column
                    ].isna().sum(),

                "actual_missing_rate_pct":
                    (
                        result[
                            value_column
                        ].isna().mean()
                        * 100
                    ),

                "file":
                    str(output_file)
            })


# ============================================================
# 17. GENERATE FIXED TRAINING DATA
# ============================================================

print("\n" + "=" * 80)
print("GENERATING FIXED TRAINING DATASETS")
print("=" * 80)

# Training corruption is random only.
# The test benchmark contains all five mechanisms.

TRAINING_RATES = [
    5,
    10,
    20,
    30
]

for sensor, split_data in splits.items():

    train_df = (
        split_data["train"]
        .copy()
        .reset_index(drop=True)
    )

    value_column = (
        datasets[sensor]["value_column"]
    )

    for seed in SEEDS:

        for rate in TRAINING_RATES:

            rng = np.random.default_rng(
                seed
            )

            result = create_random_missing(
                train_df,
                value_column,
                rate,
                rng
            )

            verify_dataset(
                train_df,
                result,
                value_column,
                rate
            )

            output_file = (
                OUTPUT_DIR /
                sensor /
                "training" /
                f"{sensor.lower()}_"
                f"train_random_{rate}pct_"
                f"seed{seed}.csv"
            )

            result.to_csv(
                output_file,
                index=False
            )

            metadata.append({

                "sensor":
                    sensor,

                "split":
                    "train",

                "scenario":
                    "random_training",

                "missing_rate_pct":
                    rate,

                "seed":
                    seed,

                "duration_hours":
                    np.nan,

                "n_observations":
                    len(result),

                "n_missing":
                    result[
                        value_column
                    ].isna().sum(),

                "actual_missing_rate_pct":
                    (
                        result[
                            value_column
                        ].isna().mean()
                        * 100
                    ),

                "file":
                    str(output_file)
            })


# ============================================================
# 18. SAVE METADATA
# ============================================================

metadata_df = pd.DataFrame(
    metadata
)

metadata_file = (
    OUTPUT_DIR /
    "missingness_metadata.csv"
)

metadata_df.to_csv(
    metadata_file,
    index=False
)

print("\n" + "=" * 80)
print("METADATA SAVED")
print("=" * 80)

print(
    f"File: {metadata_file}"
)

print(
    f"Total generated datasets: "
    f"{len(metadata_df)}"
)


# ============================================================
# 19. VERIFY ALL GENERATED FILES
# ============================================================

print("\n" + "=" * 80)
print("VERIFYING GENERATED FILES")
print("=" * 80)

verification_errors = []

for row in metadata:

    filepath = Path(
        row["file"]
    )

    if not filepath.exists():

        verification_errors.append(
            f"Missing file: {filepath}"
        )

        continue

    try:

        generated = pd.read_csv(
            filepath
        )

        value_column = (
            datasets[
                row["sensor"]
            ]["value_column"]
        )

        # Ground truth
        if row["split"] == "test":

            ground_truth = (
                splits[
                    row["sensor"]
                ]["test"]
            )

        else:

            ground_truth = (
                splits[
                    row["sensor"]
                ]["train"]
            )

        # ----------------------------------------------------
        # Check row count
        # ----------------------------------------------------

        if len(generated) != len(
            ground_truth
        ):

            verification_errors.append(
                f"Row-count mismatch: "
                f"{filepath}"
            )

            continue

        # ----------------------------------------------------
        # Check timestamps
        # ----------------------------------------------------

        if not (
            pd.to_datetime(
                generated["timestamp"]
            )
            .equals(
                ground_truth[
                    "timestamp"
                ]
                .reset_index(drop=True)
            )
        ):

            verification_errors.append(
                f"Timestamp mismatch: "
                f"{filepath}"
            )

            continue

        # ----------------------------------------------------
        # Check expected missingness
        # ----------------------------------------------------

        actual_missing = (
            generated[
                value_column
            ].isna().sum()
        )

        # Dropout is duration-based.
        if row["scenario"] != "sensor_dropout":

            expected_missing = int(
                round(
                    len(generated) *
                    row["missing_rate_pct"] /
                    100
                )
            )

            if actual_missing != (
                expected_missing
            ):

                verification_errors.append(
                    f"Missing-count mismatch: "
                    f"{filepath} "
                    f"(expected {expected_missing}, "
                    f"found {actual_missing})"
                )

                continue

        # ----------------------------------------------------
        # Check non-missing values
        # ----------------------------------------------------

        generated_missing_mask = (
            generated[
                value_column
            ].isna()
        )

        gt_values = (
            ground_truth
            .loc[
                ~generated_missing_mask,
                value_column
            ]
            .to_numpy()
        )

        generated_values = (
            generated
            .loc[
                ~generated_missing_mask,
                value_column
            ]
            .to_numpy()
        )

        if not np.array_equal(
            gt_values,
            generated_values
        ):

            verification_errors.append(
                f"Ground-truth value mismatch: "
                f"{filepath}"
            )

            continue

    except Exception as exc:

        verification_errors.append(
            f"Verification exception: "
            f"{filepath}\n{exc}"
        )


# ============================================================
# 20. FINAL VERIFICATION RESULT
# ============================================================

if verification_errors:

    print("\n" + "=" * 80)
    print("VERIFICATION FAILED")
    print("=" * 80)

    for error in verification_errors:

        print(
            "\nERROR:",
            error
        )

    raise RuntimeError(
        f"{len(verification_errors)} "
        f"verification errors detected."
    )

else:

    print(
        "\nAll generated datasets passed "
        "the verification checks."
    )


# ============================================================
# 21. VERIFY ORIGINAL FILES WERE NOT MODIFIED
# ============================================================

print("\n" + "=" * 80)
print("CHECKING ORIGINAL DATASETS")
print("=" * 80)

for sensor, filepath in FILES.items():

    original = pd.read_csv(
        filepath
    )

    value_column = (
        datasets[
            sensor
        ]["value_column"]
    )

    missing_count = (
        original[
            value_column
        ].isna().sum()
    )

    print(
        f"\n{sensor}"
    )

    print(
        f"Original observations: "
        f"{len(original)}"
    )

    print(
        f"Original missing values: "
        f"{missing_count}"
    )

    if missing_count != 0:

        raise RuntimeError(
            f"{sensor}: original dataset "
            f"was expected to be complete."
        )


# ============================================================
# 22. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("DATABASE CREATION COMPLETED SUCCESSFULLY")
print("=" * 80)

print(
    "\nOriginal ground-truth files:"
)

for filepath in FILES.values():

    print(
        f"  {filepath}"
    )

print(
    "\nFixed benchmark database:"
)

print(
    f"  {OUTPUT_DIR}"
)

print(
    "\nMetadata:"
)

print(
    f"  {metadata_file}"
)

print(
    "\nThe generated CSV files should now be treated as "
    "FIXED experimental datasets and reused unchanged "
    "for all subsequent imputation experiments."
)

print(
    "\nNo missing-data scenario should be regenerated "
    "during model training or evaluation."
)

