# -*- coding: utf-8 -*-
"""
Created on Fri Aug 14 20:36:48 2026

@author: SelOua
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. Paths
# ============================================================

DATA_DIR = Path(r"D:\PhD_2021_\Editings\Conf 2026\NZ")
FIG_DIR = DATA_DIR / "figs"

FIG_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Temperature": DATA_DIR / "T_2018.csv",
    "Humidity": DATA_DIR / "H_2018.csv",
    "Weight": DATA_DIR / "W_2018.csv",
}


# ============================================================
# 2. Read CSV files
# ============================================================

datasets = {}

for name, filepath in FILES.items():

    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    df = pd.read_csv(filepath)

    print("\n" + "=" * 70)
    print(f"{name}")
    print(f"File: {filepath}")
    print("=" * 70)

    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isna().sum())

    datasets[name] = df


# ============================================================
# 3. Detect timestamp column
# ============================================================

def detect_time_column(df):
    """
    Try to identify the timestamp column automatically.
    """

    candidates = [
        "timestamp",
        "Timestamp",
        "time",
        "Time",
        "datetime",
        "Datetime",
        "date",
        "Date"
    ]

    for col in candidates:
        if col in df.columns:
            return col

    # Fallback: try columns containing time/date/datetime
    for col in df.columns:
        col_lower = str(col).lower()

        if any(keyword in col_lower
               for keyword in ["time", "date", "stamp", "datetime"]):
            return col

    return None


time_columns = {}

for name, df in datasets.items():

    time_col = detect_time_column(df)

    if time_col is None:
        raise ValueError(
            f"Could not automatically identify a timestamp column "
            f"in {name} dataset.\nColumns: {df.columns.tolist()}"
        )

    time_columns[name] = time_col
    
    df[time_col] = pd.to_datetime(
        df[time_col],
        format="%d-%m-%y %H:%M"
    )

    # df[time_col] = pd.to_datetime(
    #     df[time_col],
    #     errors="coerce"
    # )

    print(f"\n{name} timestamp column: {time_col}")
    print("Invalid timestamps:", df[time_col].isna().sum())
    print("Start:", df[time_col].min())
    print("End:", df[time_col].max())


# ============================================================
# 4. Detect measurement column
# ============================================================

def detect_value_column(df, time_col):

    # Exclude timestamp
    candidates = [
        col for col in df.columns
        if col != time_col
    ]

    # Prefer numeric columns
    numeric_candidates = [
        col for col in candidates
        if pd.api.types.is_numeric_dtype(df[col])
    ]

    if len(numeric_candidates) == 1:
        return numeric_candidates[0]

    if len(numeric_candidates) > 1:
        print(
            f"\nMultiple numeric columns detected: "
            f"{numeric_candidates}"
        )
        print(
            "Using the first numeric column. "
            "Change this manually if necessary."
        )
        return numeric_candidates[0]

    raise ValueError(
        f"No numeric measurement column found. "
        f"Columns: {df.columns.tolist()}"
    )


value_columns = {}

for name, df in datasets.items():

    time_col = time_columns[name]
    value_col = detect_value_column(df, time_col)

    value_columns[name] = value_col

    print(f"{name} measurement column: {value_col}")


# ============================================================
# 5. Clean and sort
# ============================================================

for name, df in datasets.items():

    time_col = time_columns[name]
    value_col = value_columns[name]

    # Remove invalid timestamps
    df.dropna(subset=[time_col], inplace=True)

    # Sort chronologically
    df.sort_values(time_col, inplace=True)

    # Remove duplicate timestamps
    duplicate_count = df[time_col].duplicated().sum()

    print(
        f"\n{name}: duplicate timestamps = "
        f"{duplicate_count}"
    )

    df.drop_duplicates(
        subset=[time_col],
        keep="first",
        inplace=True
    )

    # Reset index
    df.reset_index(drop=True, inplace=True)


# ============================================================
# 6. Plot each sensor separately
# ============================================================

for name, df in datasets.items():

    time_col = time_columns[name]
    value_col = value_columns[name]

    fig, ax = plt.subplots(figsize=(16, 5))

    ax.plot(
        df[time_col],
        df[value_col],
        linewidth=0.8
    )

    ax.set_title(
        f"{name} Time Series — 2018",
        fontsize=14
    )

    ax.set_xlabel("Time")
    ax.set_ylabel(name)

    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    output_file = FIG_DIR / f"{name.lower()}_timeseries_2018.pdf"

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    print(f"Saved: {output_file}")


# ============================================================
# 7. Combined plot
# ============================================================

fig, axes = plt.subplots(
    3,
    1,
    figsize=(16, 11),
    sharex=True
)

for ax, (name, df) in zip(axes, datasets.items()):

    time_col = time_columns[name]
    value_col = value_columns[name]

    ax.plot(
        df[time_col],
        df[value_col],
        linewidth=0.7
    )

    ax.set_ylabel(name)
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Time")

fig.suptitle(
    "2018 Beehive Multivariate Sensor Time Series",
    fontsize=15
)

fig.tight_layout()

combined_file = FIG_DIR / "all_sensors_timeseries_2018.pdf"

fig.savefig(
    combined_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

print(f"\nSaved combined figure: {combined_file}")


# ============================================================
# 8. Basic sampling statistics
# ============================================================

print("\n" + "=" * 70)
print("DATASET SUMMARY")
print("=" * 70)

for name, df in datasets.items():

    time_col = time_columns[name]
    value_col = value_columns[name]

    time_diff = df[time_col].diff().dropna()

    print(f"\n{name}")
    print("-" * 40)

    print("Number of observations:", len(df))
    print("Start:", df[time_col].min())
    print("End:", df[time_col].max())

    print(
        "Median sampling interval:",
        time_diff.median()
    )

    print(
        "Minimum sampling interval:",
        time_diff.min()
    )

    print(
        "Maximum sampling interval:",
        time_diff.max()
    )

    print(
        "Mean:",
        df[value_col].mean()
    )

    print(
        "Std:",
        df[value_col].std()
    )

    print(
        "Min:",
        df[value_col].min()
    )

    print(
        "Max:",
        df[value_col].max()
    )
    