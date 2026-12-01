
from pathlib import Path
from datetime import datetime
import argparse
import shutil
import tempfile

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "docker_model"
VALIDATION_FILE = PROJECT_ROOT / "data" / "processed" / "validation.csv"

MODEL_NAME = "olist-delivery-risk-classifier"

EXPECTED_FILES = {
    "conda.yaml",
    "MLmodel",
    "model.skops",
    "python_env.yaml",
    "registered_model_meta",
    "requirements.txt",
}


def verify_model(downloaded_path, version):
    downloaded_path = Path(downloaded_path)

    if not downloaded_path.is_dir():
        raise RuntimeError(
            f"Downloaded model directory is invalid: {downloaded_path}"
        )

    missing = EXPECTED_FILES - {
        item.name for item in downloaded_path.iterdir()
    }

    if missing:
        raise RuntimeError(
            f"Missing package files: {sorted(missing)}"
        )

    # Verify registered model metadata.
    metadata_path = downloaded_path / "registered_model_meta"

    metadata = {}

    for line in metadata_path.read_text(
        encoding="utf-8"
    ).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            metadata[key.strip()] = value.strip().strip("'\"")

    if metadata.get("model_name") != MODEL_NAME:
        raise RuntimeError(
            "Exported model name does not match."
        )

    if metadata.get("model_version") != str(version):
        raise RuntimeError(
            f"Exported model version does not match requested version {version}."
        )

    registered_uri = f"models:/{MODEL_NAME}/{version}"

    registered_model = mlflow.sklearn.load_model(
        registered_uri
    )

    downloaded_model = mlflow.sklearn.load_model(
        str(downloaded_path)
    )

    # Verify validation data.
    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(
            f"Validation data not found: {VALIDATION_FILE}"
        )

    features = list(registered_model.feature_names_in_)

    validation_data = pd.read_csv(VALIDATION_FILE)

    missing_features = set(features) - set(validation_data.columns)

    if missing_features:
        raise RuntimeError(
            f"Validation data missing features: {sorted(missing_features)}"
        )

    sample = validation_data[features].head(20)

    if sample.empty:
        raise RuntimeError(
            "Validation sample is empty."
        )

    # Compare predictions from registered and downloaded models.
    registered_predictions = registered_model.predict_proba(sample)

    downloaded_predictions = downloaded_model.predict_proba(sample)

    if not np.allclose(
        registered_predictions,
        downloaded_predictions,
        rtol=1e-7,
        atol=1e-9,
    ):
        raise RuntimeError(
            "Prediction comparison failed. Export cancelled."
        )

    print("Model verification successful.")
    print(f"Registered model: {registered_uri}")
    print(f"Features checked: {len(features)}")
    print(f"Validation samples compared: {len(sample)}")
    print("Predictions match.")


def export_model(version, apply=False):
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(
            f"Model directory not found: {MODEL_DIR}"
        )

    model_uri = f"models:/{MODEL_NAME}/{version}"

    print(f"\nExporting registered model version {version}")
    print(f"Tracking URI: {mlflow.get_tracking_uri()}")

    downloaded_path = mlflow.artifacts.download_artifacts(
        artifact_uri=model_uri
    )

    downloaded_path = Path(downloaded_path)

    if not downloaded_path.is_dir():
        raise RuntimeError(
            f"Downloaded model directory is invalid: {downloaded_path}"
        )

    verify_model(downloaded_path, version)

    staging_dir = None

    try:
        staging_dir = Path(
            tempfile.mkdtemp(
                prefix="docker_model_staging_",
                dir=PROJECT_ROOT,
            )
        )

        shutil.copytree(
            downloaded_path,
            staging_dir,
            dirs_exist_ok=True,
        )

        # Normalize MLflow metadata for portable Docker packaging.
        mlmodel_path = staging_dir / "MLmodel"

        mlmodel_content = mlmodel_path.read_text(
            encoding="utf-8-sig"
        )

        mlmodel_lines = mlmodel_content.splitlines()

        if not any(
            line.startswith("artifact_path:")
            for line in mlmodel_lines
        ):
            raise RuntimeError(
                "MLmodel is missing artifact_path."
            )

        mlmodel_lines = [
            "artifact_path: ." if line.startswith("artifact_path:") else line
            for line in mlmodel_lines
        ]

        mlmodel_path.write_bytes(
            ("\n".join(mlmodel_lines) + "\n").encode("utf-8")
        )

        print(
            "MLmodel metadata normalized for portable packaging."
        )

        print("\nStaging package created successfully.")

        # Dry-run is the default.
        if not apply:
            print(
                "\nDRY RUN: Existing docker_model was not changed."
            )
            print(
                "Run again with --apply to replace it."
            )
            return

        # Create a timestamped backup.
        backup_dir = PROJECT_ROOT / (
            "docker_model.backup."
            + datetime.now().strftime("%Y%m%d_%H%M%S")
        )

        if backup_dir.exists():
            raise FileExistsError(
                f"Backup directory already exists: {backup_dir}"
            )

        print(f"\nCreating backup: {backup_dir.name}")

        MODEL_DIR.rename(backup_dir)

        try:
            staging_dir.rename(MODEL_DIR)
            staging_dir = None

        except Exception:
            # Preserve failed package if one was created.
            if MODEL_DIR.exists():
                failed_dir = PROJECT_ROOT / (
                    "docker_model.failed."
                    + datetime.now().strftime("%Y%m%d_%H%M%S")
                )

                if failed_dir.exists():
                    raise FileExistsError(
                        f"Recovery directory already exists: {failed_dir}"
                    )

                MODEL_DIR.rename(failed_dir)

            # Restore previous package.
            backup_dir.rename(MODEL_DIR)

            raise

        print("\nExport completed successfully.")
        print(f"Model version: {version}")
        print(f"Backup preserved at: {backup_dir}")

    finally:
        if staging_dir and staging_dir.exists():
            shutil.rmtree(
                staging_dir,
                ignore_errors=True,
            )


def main():
    parser = argparse.ArgumentParser(
        description="Safely export a registered MLflow model."
    )

    parser.add_argument(
        "--version",
        required=True,
        help="Registered MLflow model version to export.",
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Replace docker_model after successful verification.",
    )

    args = parser.parse_args()

    export_model(
        args.version,
        apply=args.apply,
    )


if __name__ == "__main__":
    main()
