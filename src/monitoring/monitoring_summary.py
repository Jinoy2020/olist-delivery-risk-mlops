
import json
import sqlite3
from pathlib import Path

from src.monitoring.prediction_logger import DB_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def generate_summary():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Monitoring database not found: {DB_PATH}"
        )

    with sqlite3.connect(DB_PATH, timeout=5) as connection:
        connection.row_factory = sqlite3.Row

        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(predictions)"
            ).fetchall()
        }

        if "predictions" not in {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }:
            raise ValueError("Predictions table does not exist.")

        required_columns = {
            "prediction",
            "delay_probability",
            "model_version",
            "timestamp",
        }

        missing = required_columns - columns
        if missing:
            raise ValueError(
                f"Missing required prediction columns: {sorted(missing)}"
            )

        traffic_source_column = "traffic_source" in columns

        if traffic_source_column:
            source_rows = connection.execute(
                """
                SELECT COALESCE(traffic_source, 'unknown') AS source,
                       COUNT(*) AS count
                FROM predictions
                GROUP BY COALESCE(traffic_source, 'unknown')
                """
            ).fetchall()

            source_counts = {
                row["source"]: int(row["count"])
                for row in source_rows
            }
        else:
            source_counts = {"unknown": 0}

        df_query = """
            SELECT prediction, delay_probability, model_version, timestamp
            FROM predictions
        """

        import pandas as pd

        df = pd.read_sql_query(df_query, connection)

    if df.empty:
        raise ValueError("No prediction records available.")

    summary = {
        "database_path": str(DB_PATH),
        "total_predictions": int(len(df)),
        "delayed_predictions": int((df["prediction"] == 1).sum()),
        "on_time_predictions": int((df["prediction"] == 0).sum()),
        "average_delay_probability": round(
            float(df["delay_probability"].mean()), 4
        ),
        "model_versions": sorted(
            df["model_version"].dropna().astype(str).unique().tolist()
        ),
        "latest_prediction_timestamp": str(df["timestamp"].max()),
        "traffic_source_counts": source_counts,
    }

    output_path = PROJECT_ROOT / "reports" / "monitoring_summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    return summary


if __name__ == "__main__":
    print(json.dumps(generate_summary(), indent=4))
