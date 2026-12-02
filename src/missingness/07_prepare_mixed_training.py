# -*- coding: utf-8 -*-
"""
Created on Tue Aug 18 14:16:34 2026

@author: SelOua
"""

# =============================================================================
# 07_prepare_mixed_training.py
#
# Purpose:
#   Create fixed, reproducible mixed-missingness TRAINING datasets.
#
# IMPORTANT:
#   - Existing dataMissing files are NEVER modified.
#   - Complete training datasets are used as ground truth.
#   - Mixed training datasets contain four missingness patterns:
#         random
#         periodic
#         block
#         sensor_dropout
#   - The four components are non-overlapping.
#   - Total missingness is controlled at:
#         5%, 10%, 20%, 30%, 40%, 50%
#   - All previously used seeds are retained.
# =============================================================================

from pathlib import Path
import json
import numpy as np
import pandas as pd


# =============================================================================
# PATHS
# =============================================================================

BASE_DIR = Path(r"D:\PhD_2021_\Editings\Conf 2026\NZ")

DATA_MISSING_DIR = BASE_DIR / "dataMissing"

OUTPUT_DIR = DATA_MISSING_DIR

METADATA_DIR = DATA_MISSING_DIR / "metadata"

METADATA_FILE = METADATA_DIR / "mixed_training_metadata.csv"


# =============================================================================
# EXPERIMENT CONFIGURATION
# =============================================================================

TRAINING_SEEDS = [42, 123, 2024, 3407, 5678]

MISSINGNESS_SEEDS = [42, 123, 2024]

MISSING_RATES = [5, 10, 20, 30, 40, 50]

MISSINGNESS_TYPES = [
    "random",
    "periodic",
    "block",
    "sensor_dropout",
]

SENSORS = {
    "Temperature": {
        "file": DATA_MISSING_DIR
        / "Temperature"
        / "complete"
        / "temperature_train_complete.csv",
        "time_col": "timestamp",
        "value_col": "temperature",
    },

    "Humidity": {
        "file": DATA_MISSING_DIR
        / "Humidity"
        / "complete"
        / "humidity_train_complete.csv",
        "time_col": "timestamp",
        "value_col": "humidity",
    },

    "Weight": {
        "file": DATA_MISSING_DIR
        / "Weight"
        / "complete"
        / "weight_train_complete.csv",
        "time_col": "timestamp",
        "value_col": "weight",
    },
}


# =============================================================================
# GENERAL UTILITIES
# =============================================================================

def ensure_directories():
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    for sensor in SENSORS:
        (
            OUTPUT_DIR
            / sensor
            / "mixed_training"
        ).mkdir(parents=True, exist_ok=True)


def load_training_data(sensor):
    """
    Load the COMPLETE training dataset for the selected sensor.

    This function:
        - reads only the existing *_train_complete.csv file
        - supports both timestamp formats used in this project
        - validates timestamp and measurement columns
        - preserves all original measurement values
        - does NOT modify or overwrite any existing file
        - returns a clean DataFrame used later to create mixed_training files
    """

    # -------------------------------------------------------------------------
    # Sensor configuration
    # -------------------------------------------------------------------------

    if sensor not in SENSORS:
        raise KeyError(
            f"Unknown sensor: {sensor}. "
            f"Available sensors: {list(SENSORS.keys())}"
        )

    info = SENSORS[sensor]

    filepath = info["file"]
    time_col = info["time_col"]
    value_col = info["value_col"]

    # -------------------------------------------------------------------------
    # Verify source file
    # -------------------------------------------------------------------------

    if not filepath.exists():
        raise FileNotFoundError(
            f"{sensor}: complete training file not found:\n"
            f"{filepath}"
        )

    # -------------------------------------------------------------------------
    # Load existing complete training data
    # -------------------------------------------------------------------------

    df = pd.read_csv(filepath)

    # -------------------------------------------------------------------------
    # Verify required columns
    # -------------------------------------------------------------------------

    if time_col not in df.columns:
        raise ValueError(
            f"{sensor}: timestamp column '{time_col}' "
            f"not found in:\n{filepath}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    if value_col not in df.columns:
        raise ValueError(
            f"{sensor}: value column '{value_col}' "
            f"not found in:\n{filepath}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    # -------------------------------------------------------------------------
    # Preserve raw timestamp strings
    #
    # Two formats exist in the project:
    #
    # Original HOBOS CSV:
    #     01-01-18 0:00
    #
    # Previously generated complete split CSV:
    #     2018-01-01 00:00:00
    # -------------------------------------------------------------------------

    raw_time = (
        df[time_col]
        .astype(str)
        .str.strip()
    )

    # -------------------------------------------------------------------------
    # First try the format used in the original HOBOS files
    # -------------------------------------------------------------------------

    parsed_time = pd.to_datetime(
        raw_time,
        format="%d-%m-%y %H:%M",
        errors="coerce"
    )

    # -------------------------------------------------------------------------
    # Fallback:
    # format used by the already-created complete training CSV files
    # -------------------------------------------------------------------------

    fallback_mask = parsed_time.isna()

    if fallback_mask.any():

        parsed_time.loc[fallback_mask] = pd.to_datetime(
            raw_time.loc[fallback_mask],
            format="%Y-%m-%d %H:%M:%S",
            errors="coerce"
        )

    # -------------------------------------------------------------------------
    # Final timestamp validation
    # -------------------------------------------------------------------------

    invalid_timestamp_mask = parsed_time.isna()

    if invalid_timestamp_mask.any():

        print("\n" + "=" * 80)
        print(f"INVALID TIMESTAMPS — {sensor}")
        print("=" * 80)

        print(f"Source file: {filepath}")

        print(
            f"Invalid timestamp count: "
            f"{invalid_timestamp_mask.sum()}"
        )

        print("\nExamples:")

        print(
            raw_time.loc[invalid_timestamp_mask]
            .head(10)
            .to_string(index=False)
        )

        raise ValueError(
            f"{sensor}: "
            f"{invalid_timestamp_mask.sum()} "
            f"invalid timestamps detected."
        )

    # Assign parsed timestamps in memory only.
    # The source CSV is NOT modified.
    df[time_col] = parsed_time

    # -------------------------------------------------------------------------
    # Validate measurement values
    #
    # Complete training data must contain no missing ground-truth values.
    # -------------------------------------------------------------------------

    numeric_values = pd.to_numeric(
        df[value_col],
        errors="coerce"
    )

    invalid_value_mask = numeric_values.isna()

    if invalid_value_mask.any():

        print("\n" + "=" * 80)
        print(f"INVALID VALUES — {sensor}")
        print("=" * 80)

        print(f"Source file: {filepath}")

        print(
            f"Invalid/missing measurement count: "
            f"{invalid_value_mask.sum()}"
        )

        raise ValueError(
            f"{sensor}: complete training dataset contains "
            f"{invalid_value_mask.sum()} invalid or missing "
            f"values in '{value_col}'."
        )

    df[value_col] = numeric_values

    # -------------------------------------------------------------------------
    # Chronological ordering
    # -------------------------------------------------------------------------

    df = (
        df
        .sort_values(time_col)
        .reset_index(drop=True)
    )

    # -------------------------------------------------------------------------
    # Integrity check: duplicate timestamps
    #
    # Do NOT silently drop duplicates.
    # Complete datasets were already created and validated previously.
    # -------------------------------------------------------------------------

    duplicate_count = (
        df[time_col]
        .duplicated()
        .sum()
    )

    if duplicate_count > 0:
        raise ValueError(
            f"{sensor}: {duplicate_count} duplicate timestamps "
            f"detected in complete training data."
        )

    # -------------------------------------------------------------------------
    # Final integrity check
    # -------------------------------------------------------------------------

    if len(df) == 0:
        raise ValueError(
            f"{sensor}: complete training dataset is empty."
        )

    # -------------------------------------------------------------------------
    # Report
    # -------------------------------------------------------------------------

    print(
        f"{sensor}: loaded {len(df)} complete training observations | "
        f"{df[time_col].min()} -> {df[time_col].max()}"
    )

    print(
        f"{sensor}: ground-truth missing values = "
        f"{df[value_col].isna().sum()}"
    )

    # -------------------------------------------------------------------------
    # Return in-memory DataFrame only
    # -------------------------------------------------------------------------

    return df


# =============================================================================
# TARGET NUMBER OF MISSING VALUES
# =============================================================================

def target_missing_count(n, rate_pct):
    """
    Number of values that should be missing.

    We use round() and guarantee at least one missing value for
    any positive requested rate.
    """

    if rate_pct <= 0:
        return 0

    count = int(round(n * rate_pct / 100.0))

    return max(1, min(count, n - 1))


# =============================================================================
# MIXED MISSINGNESS GENERATOR
# =============================================================================

def create_mixed_missing_indices(
    n,
    total_missing,
    seed,
):
    """
    Create non-overlapping missing indices representing four
    different missingness patterns.

    The total number of missing values is exactly total_missing.

    The missing positions are divided approximately equally between:

        random
        periodic
        block
        sensor_dropout

    The resulting union contains no duplicate indices.
    """

    rng = np.random.default_rng(seed)

    if total_missing <= 0:
        return np.array([], dtype=int), {}

    if total_missing >= n:
        total_missing = n - 1

    # -------------------------------------------------------------------------
    # Split total missingness among four mechanisms
    # -------------------------------------------------------------------------

    base = total_missing // 4
    remainder = total_missing % 4

    counts = {
        missing_type: base
        for missing_type in MISSINGNESS_TYPES
    }

    for i in range(remainder):
        counts[MISSINGNESS_TYPES[i]] += 1

    # -------------------------------------------------------------------------
    # We construct one global pool of candidate positions.
    # The mechanisms then select disjoint subsets from that pool.
    # -------------------------------------------------------------------------

    available = np.arange(n)

    rng.shuffle(available)

    cursor = 0

    selected = {}

    # -------------------------------------------------------------------------
    # RANDOM
    # -------------------------------------------------------------------------

    random_count = counts["random"]

    selected["random"] = available[
        cursor:cursor + random_count
    ]

    cursor += random_count

    # -------------------------------------------------------------------------
    # PERIODIC
    #
    # Approximate periodic behaviour is created by selecting positions
    # at regular intervals, but only from positions that have not
    # already been assigned.
    # -------------------------------------------------------------------------

    periodic_count = counts["periodic"]

    if periodic_count > 0:

        step = max(
            1,
            n // periodic_count
        )

        periodic_candidates = np.arange(
            0,
            n,
            step,
            dtype=int
        )

        periodic_candidates = periodic_candidates[
            ~np.isin(periodic_candidates, selected["random"])
        ]

        rng.shuffle(periodic_candidates)

        selected["periodic"] = periodic_candidates[
            :periodic_count
        ]

        # If insufficient candidates were generated,
        # fill from remaining positions.
        if len(selected["periodic"]) < periodic_count:

            used = np.concatenate(
                list(selected.values())
            )

            remaining = np.setdiff1d(
                np.arange(n),
                used,
                assume_unique=False
            )

            rng.shuffle(remaining)

            needed = periodic_count - len(
                selected["periodic"]
            )

            selected["periodic"] = np.concatenate([
                selected["periodic"],
                remaining[:needed]
            ])

    else:
        selected["periodic"] = np.array([], dtype=int)

    # -------------------------------------------------------------------------
    # BLOCK
    #
    # Create contiguous blocks while respecting already selected indices.
    # -------------------------------------------------------------------------

    block_count = counts["block"]

    if block_count > 0:

        used = np.concatenate(
            list(selected.values())
        )

        remaining = np.setdiff1d(
            np.arange(n),
            used,
            assume_unique=False
        )

        if len(remaining) == 0:
            raise RuntimeError(
                "No positions remain for block missingness."
            )

        # Number of candidate blocks.
        n_blocks = max(
            1,
            min(
                block_count // 10,
                20
            )
        )

        block_candidates = []

        # Random starting points.
        starts = rng.choice(
            remaining,
            size=min(
                n_blocks,
                len(remaining)
            ),
            replace=False
        )

        # Approximately equal block sizes.
        block_size = max(
            1,
            int(np.ceil(block_count / n_blocks))
        )

        for start in starts:

            block = np.arange(
                start,
                min(
                    start + block_size,
                    n
                )
            )

            block = block[
                np.isin(block, remaining)
            ]

            block_candidates.extend(
                block.tolist()
            )

            if len(block_candidates) >= block_count:
                break

        block_candidates = np.array(
            block_candidates,
            dtype=int
        )

        # Remove accidental duplicates.
        block_candidates = np.unique(
            block_candidates
        )

        if len(block_candidates) < block_count:

            remaining2 = np.setdiff1d(
                remaining,
                block_candidates,
                assume_unique=False
            )

            rng.shuffle(remaining2)

            needed = (
                block_count
                - len(block_candidates)
            )

            block_candidates = np.concatenate([
                block_candidates,
                remaining2[:needed]
            ])

        selected["block"] = block_candidates[
            :block_count
        ]

    else:
        selected["block"] = np.array([], dtype=int)

    # -------------------------------------------------------------------------
    # SENSOR DROPOUT
    #
    # Since each sensor is represented as one univariate time series,
    # sensor dropout is represented as a contiguous outage.
    # -------------------------------------------------------------------------

    dropout_count = counts["sensor_dropout"]

    if dropout_count > 0:

        used = np.concatenate(
            list(selected.values())
        )

        remaining = np.setdiff1d(
            np.arange(n),
            used,
            assume_unique=False
        )

        if len(remaining) < dropout_count:
            raise RuntimeError(
                "Insufficient positions remain for sensor dropout."
            )

        # Try several contiguous candidates and choose one
        # containing the largest number of still-available points.
        candidate_starts = rng.choice(
            np.arange(n),
            size=min(100, n),
            replace=False
        )

        best_block = None
        best_count = -1

        for start in candidate_starts:

            candidate = np.arange(
                start,
                min(
                    start + dropout_count,
                    n
                )
            )

            candidate = candidate[
                np.isin(candidate, remaining)
            ]

            if len(candidate) > best_count:
                best_count = len(candidate)
                best_block = candidate

            if len(candidate) == dropout_count:
                break

        selected["sensor_dropout"] = best_block[
            :dropout_count
        ]

        if len(selected["sensor_dropout"]) < dropout_count:

            used_now = np.concatenate(
                list(selected.values())
            )

            remaining2 = np.setdiff1d(
                np.arange(n),
                used_now,
                assume_unique=False
            )

            rng.shuffle(remaining2)

            needed = (
                dropout_count
                - len(selected["sensor_dropout"])
            )

            selected["sensor_dropout"] = np.concatenate([
                selected["sensor_dropout"],
                remaining2[:needed]
            ])

    else:
        selected["sensor_dropout"] = np.array([], dtype=int)

    # -------------------------------------------------------------------------
    # FINAL VALIDATION
    # -------------------------------------------------------------------------

    all_indices = np.concatenate([
        selected[name]
        for name in MISSINGNESS_TYPES
    ])

    if len(all_indices) != total_missing:
        raise RuntimeError(
            f"Mixed missingness construction failed: "
            f"expected {total_missing}, "
            f"obtained {len(all_indices)}."
        )

    if len(np.unique(all_indices)) != len(all_indices):
        raise RuntimeError(
            "Mixed missingness contains overlapping indices."
        )

    return np.sort(all_indices), selected


# =============================================================================
# CREATE ONE DATASET
# =============================================================================

def create_dataset(
    df,
    sensor,
    rate_pct,
    seed,
):
    info = SENSORS[sensor]

    value_col = info["value_col"]

    result = df.copy()

    n = len(result)

    total_missing = target_missing_count(
        n,
        rate_pct
    )

    missing_indices, component_indices = (
        create_mixed_missing_indices(
            n=n,
            total_missing=total_missing,
            seed=seed,
        )
    )

    # Preserve the original values for all non-missing rows.
    result.loc[
        missing_indices,
        value_col
    ] = np.nan

    actual_missing = int(
        result[value_col].isna().sum()
    )

    actual_rate = (
        actual_missing / n * 100
    )

    # -------------------------------------------------------------------------
    # Metadata
    # -------------------------------------------------------------------------

    metadata = {
        "sensor": sensor,
        "dataset_type": "mixed_training",
        "requested_missing_rate_pct": rate_pct,
        "actual_missing_rate_pct": actual_rate,
        "n_observations": n,
        "n_missing": actual_missing,
        "seed": seed,
        "random_count": len(
            component_indices["random"]
        ),
        "periodic_count": len(
            component_indices["periodic"]
        ),
        "block_count": len(
            component_indices["block"]
        ),
        "sensor_dropout_count": len(
            component_indices["sensor_dropout"]
        ),
        "missing_indices": json.dumps(
            missing_indices.tolist()
        ),
    }

    return result, metadata


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 80)
    print("CREATING MIXED-MISSINGNESS TRAINING DATASETS")
    print("=" * 80)

    print("\nExisting datasets will NOT be modified.")
    print(f"Training seeds       : {TRAINING_SEEDS}")
    print(f"Missingness seeds    : {MISSINGNESS_SEEDS}")
    print(f"Missingness rates    : {MISSING_RATES}")
    print(
        "Patterns             : "
        + ", ".join(MISSINGNESS_TYPES)
    )

    ensure_directories()

    metadata_rows = []

    # -------------------------------------------------------------------------
    # Load each complete training dataset
    # -------------------------------------------------------------------------

    for sensor in SENSORS:

        print("\n" + "-" * 80)
        print(sensor)
        print("-" * 80)

        df = load_training_data(sensor)

        print(
            f"Observations: {len(df)}"
        )

        # ---------------------------------------------------------------------
        # For each requested missing rate
        # ---------------------------------------------------------------------

        for rate in MISSING_RATES:

            # -----------------------------------------------------------------
            # Create one fixed missingness configuration for each
            # missingness seed.
            #
            # The training seeds are deliberately not used to alter the
            # missingness pattern. This separates:
            #
            #   missingness_seed -> missing-data configuration
            #   training_seed    -> model stochasticity
            #
            # exactly as in the existing experimental design.
            # -----------------------------------------------------------------

            for missingness_seed in MISSINGNESS_SEEDS:

                result, metadata = create_dataset(
                    df=df,
                    sensor=sensor,
                    rate_pct=rate,
                    seed=missingness_seed,
                )

                filename = (
                    f"{sensor.lower()}"
                    f"_mixed_train_"
                    f"{rate}pct_"
                    f"seed{missingness_seed}.csv"
                )

                output_file = (
                    OUTPUT_DIR
                    / sensor
                    / "mixed_training"
                    / filename
                )

                # -------------------------------------------------------------
                # Never overwrite an existing dataset.
                # -------------------------------------------------------------

                if output_file.exists():

                    print(
                        f"EXISTS — keeping: "
                        f"{output_file.name}"
                    )

                    existing = pd.read_csv(
                        output_file
                    )

                    info = SENSORS[sensor]

                    existing_missing = int(
                        existing[
                            info["value_col"]
                        ].isna().sum()
                    )

                    expected_missing = metadata[
                        "n_missing"
                    ]

                    if existing_missing != expected_missing:
                        raise RuntimeError(
                            "Existing file has an unexpected "
                            f"missing count:\n{output_file}"
                        )

                else:

                    result.to_csv(
                        output_file,
                        index=False
                    )

                    print(
                        f"Created: "
                        f"{output_file.name} | "
                        f"requested={rate}% | "
                        f"actual="
                        f"{metadata['actual_missing_rate_pct']:.4f}% | "
                        f"missing="
                        f"{metadata['n_missing']}"
                    )

                metadata["file"] = str(
                    output_file
                )

                metadata[
                    "missingness_seed"
                ] = missingness_seed

                metadata_rows.append(
                    metadata
                )

    # =========================================================================
    # SAVE METADATA
    # =========================================================================

    metadata_df = pd.DataFrame(
        metadata_rows
    )

    metadata_df.to_csv(
        METADATA_FILE,
        index=False
    )

    # =========================================================================
    # FINAL VALIDATION
    # =========================================================================

    print("\n" + "=" * 80)
    print("FINAL VALIDATION")
    print("=" * 80)

    expected_files = (
        len(SENSORS)
        * len(MISSING_RATES)
        * len(MISSINGNESS_SEEDS)
    )

    actual_files = len(metadata_df)

    print(
        f"Expected dataset configurations: "
        f"{expected_files}"
    )

    print(
        f"Recorded dataset configurations: "
        f"{actual_files}"
    )

    if actual_files != expected_files:
        raise RuntimeError(
            "Unexpected number of mixed-training datasets."
        )

    print("\nFiles per sensor:")

    print(
        metadata_df.groupby("sensor")
        .size()
    )

    print("\nMissingness distribution:")

    print(
        metadata_df.groupby(
            [
                "sensor",
                "requested_missing_rate_pct"
            ]
        )["n_missing"]
        .first()
    )

    print("\nMetadata saved:")

    print(METADATA_FILE)

    print("\n" + "=" * 80)
    print("MIXED TRAINING DATASETS CREATED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()