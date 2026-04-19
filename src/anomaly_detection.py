import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest


def ensure_output_dir(output_path: Path) -> None:
    output_path.mkdir(parents=True, exist_ok=True)


def generate_sample_data(file_path: Path, n_rows: int = 300, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    timestamps = pd.date_range(start="2025-01-01", periods=n_rows, freq="h")

    df = pd.DataFrame({
        "timestamp": timestamps,
        "cpu_usage": rng.normal(loc=45, scale=10, size=n_rows).clip(5, 100),
        "memory_usage": rng.normal(loc=55, scale=12, size=n_rows).clip(10, 100),
        "disk_io": rng.normal(loc=120, scale=25, size=n_rows).clip(10, 400),
        "network_traffic": rng.normal(loc=300, scale=70, size=n_rows).clip(20, 900),
        "failed_login_attempts": rng.poisson(lam=2, size=n_rows)
    })

    anomaly_indices = rng.choice(n_rows, size=12, replace=False)
    df.loc[anomaly_indices[:4], "cpu_usage"] = rng.integers(90, 100, size=4)
    df.loc[anomaly_indices[4:8], "network_traffic"] = rng.integers(700, 950, size=4)
    df.loc[anomaly_indices[8:], "failed_login_attempts"] = rng.integers(15, 35, size=4)

    df.to_csv(file_path, index=False)
    return df


def calculate_zscore_flags(df: pd.DataFrame, numeric_cols: list[str], threshold: float = 3.0) -> pd.DataFrame:
    result = df.copy()

    zscore_columns = []
    for col in numeric_cols:
        mean_val = result[col].mean()
        std_val = result[col].std(ddof=0)

        if std_val == 0:
            result[f"{col}_zscore"] = 0.0
        else:
            result[f"{col}_zscore"] = (result[col] - mean_val) / std_val

        zscore_columns.append(f"{col}_zscore")

    result["zscore_anomaly"] = result[zscore_columns].abs().max(axis=1) > threshold
    return result


def run_isolation_forest(df: pd.DataFrame, numeric_cols: list[str], contamination: float = 0.04) -> pd.DataFrame:
    result = df.copy()

    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42
    )

    preds = model.fit_predict(result[numeric_cols])
    scores = model.decision_function(result[numeric_cols])

    result["iforest_prediction"] = preds
    result["iforest_anomaly"] = result["iforest_prediction"] == -1
    result["iforest_score"] = scores

    return result


def save_line_plot(df: pd.DataFrame, output_file: Path) -> None:
    plt.figure(figsize=(12, 6))
    plt.plot(df["timestamp"], df["cpu_usage"], label="CPU Usage")

    anomalies = df[df["iforest_anomaly"]]
    plt.scatter(
        anomalies["timestamp"],
        anomalies["cpu_usage"],
        label="Isolation Forest Anomalies"
    )

    plt.title("CPU Usage Over Time with Detected Anomalies")
    plt.xlabel("Timestamp")
    plt.ylabel("CPU Usage (%)")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()


def save_scatter_plot(df: pd.DataFrame, output_file: Path) -> None:
    plt.figure(figsize=(10, 6))

    normal = df[~df["iforest_anomaly"]]
    anomalous = df[df["iforest_anomaly"]]

    plt.scatter(
        normal["network_traffic"],
        normal["failed_login_attempts"],
        label="Normal"
    )
    plt.scatter(
        anomalous["network_traffic"],
        anomalous["failed_login_attempts"],
        label="Anomaly"
    )

    plt.title("Network Traffic vs Failed Login Attempts")
    plt.xlabel("Network Traffic")
    plt.ylabel("Failed Login Attempts")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data"
    output_dir = base_dir / "output"

    ensure_output_dir(data_dir)
    ensure_output_dir(output_dir)

    data_file = data_dir / "system_events.csv"

    if data_file.exists():
        df = pd.read_csv(data_file)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    else:
        df = generate_sample_data(data_file)

    numeric_cols = [
        "cpu_usage",
        "memory_usage",
        "disk_io",
        "network_traffic",
        "failed_login_attempts"
    ]

    df = calculate_zscore_flags(df, numeric_cols)
    df = run_isolation_forest(df, numeric_cols)

    df["final_anomaly_flag"] = df["zscore_anomaly"] | df["iforest_anomaly"]

    output_csv = output_dir / "anomalies_detected.csv"
    df.to_csv(output_csv, index=False)

    save_line_plot(df, output_dir / "cpu_usage_anomalies.png")
    save_scatter_plot(df, output_dir / "scatter_anomalies.png")

    print("Project completed successfully.")
    print(f"Input data: {data_file}")
    print(f"Output CSV: {output_csv}")
    print(f"Total anomalies detected: {df['final_anomaly_flag'].sum()}")


if __name__ == "__main__":
    main()