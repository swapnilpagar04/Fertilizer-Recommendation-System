"""Train the Stage 2 Random Forest fertilizer recommendation model.

Reads `data/fertilizer.csv` (or falls back to `data/Fertilizer Prediction.csv`),
cleans column names and values, encodes `Soil Type`, `Crop Type`, and
`Fertilizer Name`, trains a RandomForestClassifier, and saves the model,
encoders, and metadata into `models/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DEFAULT_DATA_CANDIDATES = (
    Path("data/fertilizer.csv"),
    Path("data/Fertilizer Prediction.csv"),
)

COLUMN_RENAME_MAP = {
    "temparature": "Temperature",
    "temperature": "Temperature",
    "humidity": "Humidity",
    "moisture": "Moisture",
    "soil type": "Soil Type",
    "soil_type": "Soil Type",
    "crop type": "Crop Type",
    "crop_type": "Crop Type",
    "nitrogen": "Nitrogen",
    "potassium": "Potassium",
    "phosphorous": "Phosphorus",
    "phosphorus": "Phosphorus",
    "fertilizer name": "Fertilizer Name",
    "fertilizer_name": "Fertilizer Name",
    "fertilizer": "Fertilizer Name",
}

FEATURE_COLUMNS = [
    "Temperature",
    "Humidity",
    "Moisture",
    "Soil Type",
    "Crop Type",
    "Nitrogen",
    "Potassium",
    "Phosphorus",
]
NUMERIC_COLUMNS = [
    "Temperature",
    "Humidity",
    "Moisture",
    "Nitrogen",
    "Potassium",
    "Phosphorus",
]
CATEGORICAL_COLUMNS = ["Soil Type", "Crop Type"]
TARGET_COLUMN = "Fertilizer Name"


def resolve_data_path(explicit_path: str | None) -> Path:
    if explicit_path:
        path = Path(explicit_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found at: {path}")
        return path

    for candidate in DEFAULT_DATA_CANDIDATES:
        if candidate.exists():
            return candidate

    searched = ", ".join(str(p) for p in DEFAULT_DATA_CANDIDATES)
    raise FileNotFoundError(f"Could not find fertilizer dataset. Searched: {searched}")


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    renamed = {}
    for col in df.columns:
        normalized = " ".join(str(col).strip().lower().split())
        renamed[col] = COLUMN_RENAME_MAP.get(normalized, str(col).strip())
    df = df.rename(columns=renamed)

    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. Available columns: {list(df.columns)}"
        )

    df = df[required].copy()

    for col in CATEGORICAL_COLUMNS + [TARGET_COLUMN]:
        df[col] = df[col].astype(str).str.strip()

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = before - len(df)
    if dropped > 0:
        print(f"Dropped {dropped} row(s) containing missing/invalid values.")

    return df


def train(data_path: Path, models_dir: Path, n_estimators: int, max_depth: int | None, min_samples_leaf: int) -> None:
    print(f"Loading dataset: {data_path}")
    raw_df = pd.read_csv(data_path)
    df = clean_dataframe(raw_df)
    print(f"Cleaned dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    soil_encoder = LabelEncoder()
    crop_encoder = LabelEncoder()
    fertilizer_encoder = LabelEncoder()

    X = df[FEATURE_COLUMNS].copy()
    X["Soil Type"] = soil_encoder.fit_transform(X["Soil Type"])
    X["Crop Type"] = crop_encoder.fit_transform(X["Crop Type"])
    y = fertilizer_encoder.fit_transform(df[TARGET_COLUMN])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print(
        f"Training RandomForestClassifier on {len(X_train):,} samples "
        f"(test: {len(X_test):,}, classes: {len(fertilizer_encoder.classes_)})..."
    )
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Random Baseline (uniform {len(fertilizer_encoder.classes_)} classes): {100.0 / len(fertilizer_encoder.classes_):.2f}%")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=fertilizer_encoder.classes_,
            zero_division=0,
        )
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "fertilizer_model.joblib"
    soil_enc_path = models_dir / "soil_encoder.joblib"
    crop_enc_path = models_dir / "crop_encoder.joblib"
    fert_enc_path = models_dir / "fertilizer_encoder.joblib"
    metadata_path = models_dir / "fertilizer_metadata.json"

    joblib.dump(model, model_path, compress=3)
    joblib.dump(soil_encoder, soil_enc_path)
    joblib.dump(crop_encoder, crop_enc_path)
    joblib.dump(fertilizer_encoder, fert_enc_path)

    feature_ranges = {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "median": float(df[col].median()),
        }
        for col in NUMERIC_COLUMNS
    }
    metadata = {
        "data_path": str(data_path),
        "num_rows": int(len(df)),
        "feature_columns": FEATURE_COLUMNS,
        "numeric_columns": NUMERIC_COLUMNS,
        "soil_classes": soil_encoder.classes_.tolist(),
        "crop_classes": crop_encoder.classes_.tolist(),
        "fertilizer_classes": fertilizer_encoder.classes_.tolist(),
        "feature_ranges": feature_ranges,
        "test_accuracy": round(float(acc), 6),
        "model_params": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "random_state": 42,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    model_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"Saved model ({model_mb:.2f} MB) -> {model_path}")
    print(f"Saved encoders -> {soil_enc_path}, {crop_enc_path}, {fert_enc_path}")
    print(f"Saved metadata -> {metadata_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 RandomForest fertilizer recommender.")
    parser.add_argument("--data", type=str, default=None, help="Path to fertilizer CSV file.")
    parser.add_argument("--models-dir", type=str, default="models", help="Output directory for model artifacts.")
    parser.add_argument("--n-estimators", type=int, default=150, help="Number of trees in the forest.")
    parser.add_argument("--max-depth", type=int, default=16, help="Maximum tree depth (0 for unlimited).")
    parser.add_argument("--min-samples-leaf", type=int, default=5, help="Minimum samples required at a leaf node.")
    args = parser.parse_args()

    max_depth = None if args.max_depth == 0 else args.max_depth
    data_path = resolve_data_path(args.data)
    train(
        data_path=data_path,
        models_dir=Path(args.models_dir),
        n_estimators=args.n_estimators,
        max_depth=max_depth,
        min_samples_leaf=args.min_samples_leaf,
    )


if __name__ == "__main__":
    main()
