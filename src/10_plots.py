from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

def complete_series_plot(df, value_col, path, title):
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(df["timestamp"], df[value_col], linewidth=0.8)
    ax.set_xlabel("Time")
    ax.set_ylabel(value_col)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    _save(fig, path)

def reconstruction_plot(df, value_col, path, title):
    fig, ax = plt.subplots(figsize=(14, 4.5))

    ax.plot(
        df["timestamp"],
        df["ground_truth"],
        linewidth=0.85,
        label="Ground truth"
    )

    m = df["is_missing"].astype(bool)
    ax.plot(
        df.loc[m, "timestamp"],
        df.loc[m, "prediction"],
        linestyle="none",
        marker="o",
        markersize=2.6,
        label="Imputed values"
    )

    ax.set_xlabel("Time")
    ax.set_ylabel(value_col)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    _save(fig, path)

def missing_zoom_plot(df, value_col, path, title, padding=12):
    m = df["is_missing"].to_numpy(bool)
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return

    # Select a compact region around the first missing run.
    start = idx[0]
    end = start
    while end + 1 < len(m) and m[end + 1]:
        end += 1

    lo = max(0, start - padding)
    hi = min(len(df), end + padding + 1)
    d = df.iloc[lo:hi]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(d["timestamp"], d["ground_truth"], linewidth=1.0, label="Ground truth")
    dm = d["is_missing"].astype(bool)
    ax.plot(
        d.loc[dm, "timestamp"],
        d.loc[dm, "prediction"],
        linestyle="none",
        marker="o",
        markersize=4,
        label="Imputed values"
    )
    ax.set_xlabel("Time")
    ax.set_ylabel(value_col)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    _save(fig, path)

def metric_summary_plot(summary, sensor, metric, path):
    d = summary[summary["sensor"] == sensor].copy()
    if d.empty:
        return
    g = d.groupby("model")[f"{metric}_mean"].mean().sort_values()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(g.index, g.values)
    ax.set_ylabel(metric)
    ax.set_title(f"{sensor} — {metric}")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    _save(fig, path)
