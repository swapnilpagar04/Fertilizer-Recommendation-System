"""Two-Stage Fertilizer Recommendation System (Streamlit UI).

Stage 1: Detects the crop from an uploaded image using the MobileNetV2 model
         (`models/crop_model.h5` + `models/classes.json`).
Stage 2: Maps the detected crop name to the fertilizer dataset's `Crop Type`
         label and combines it with soil/weather inputs to recommend a
         fertilizer via the trained Random Forest model (`models/`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

MODELS_DIR = Path("models")
CROP_MODEL_PATH = MODELS_DIR / "crop_model.h5"
CLASSES_PATH = MODELS_DIR / "classes.json"
FERTILIZER_MODEL_PATH = MODELS_DIR / "fertilizer_model.joblib"
SOIL_ENCODER_PATH = MODELS_DIR / "soil_encoder.joblib"
CROP_ENCODER_PATH = MODELS_DIR / "crop_encoder.joblib"
FERTILIZER_ENCODER_PATH = MODELS_DIR / "fertilizer_encoder.joblib"
METADATA_PATH = MODELS_DIR / "fertilizer_metadata.json"

IMG_SIZE = (224, 224)
DEFAULT_FEATURE_COLUMNS = [
    "Temperature",
    "Humidity",
    "Moisture",
    "Soil Type",
    "Crop Type",
    "Nitrogen",
    "Potassium",
    "Phosphorus",
]

# Synonym mapping from vision folder names to CSV `Crop Type` labels.
CROP_LABEL_SYNONYMS = {
    "rice": "Paddy",
}


@st.cache_resource
def load_fertilizer_artifacts() -> dict[str, Any]:
    missing = [
        p
        for p in (
            FERTILIZER_MODEL_PATH,
            SOIL_ENCODER_PATH,
            CROP_ENCODER_PATH,
            FERTILIZER_ENCODER_PATH,
        )
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing Stage 2 model artifact(s): "
            + ", ".join(str(p) for p in missing)
            + ". Run `python train_fertilizer.py` first."
        )

    metadata: dict[str, Any] = {}
    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    return {
        "model": joblib.load(FERTILIZER_MODEL_PATH),
        "soil_encoder": joblib.load(SOIL_ENCODER_PATH),
        "crop_encoder": joblib.load(CROP_ENCODER_PATH),
        "fertilizer_encoder": joblib.load(FERTILIZER_ENCODER_PATH),
        "metadata": metadata,
    }


@st.cache_resource
def load_vision_artifacts() -> dict[str, Any]:
    missing = [p for p in (CROP_MODEL_PATH, CLASSES_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing Stage 1 vision artifact(s): "
            + ", ".join(str(p) for p in missing)
            + ". Run `python train_crop_vision.py` first."
        )

    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for Stage 1 crop image classification. "
            "Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    model = tf.keras.models.load_model(CROP_MODEL_PATH, compile=False)
    classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    return {"model": model, "classes": classes}


def predict_crop(image: Image.Image, vision_artifacts: dict[str, Any]) -> tuple[str, float, pd.DataFrame]:
    resized = image.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    batch = np.expand_dims(arr, axis=0)

    probs = np.asarray(vision_artifacts["model"].predict(batch, verbose=0)[0], dtype=np.float64)
    classes: list[str] = vision_artifacts["classes"]

    best_idx = int(np.argmax(probs))
    detected_crop = classes[best_idx]
    confidence = float(probs[best_idx])

    scores_df = (
        pd.DataFrame({"Crop": classes, "Confidence": probs})
        .sort_values("Confidence", ascending=False)
        .reset_index(drop=True)
    )
    return detected_crop, confidence, scores_df


def map_crop_to_dataset(detected_crop: str, valid_crop_classes: list[str]) -> str | None:
    lookup = {label.strip().lower(): label for label in valid_crop_classes}
    key = detected_crop.strip().lower()
    if key in lookup:
        return lookup[key]
    synonym = CROP_LABEL_SYNONYMS.get(key)
    if synonym and synonym.strip().lower() in lookup:
        return lookup[synonym.strip().lower()]
    return None


def predict_fertilizer(
    artifacts: dict[str, Any],
    crop_type: str,
    soil_type: str,
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    temperature: float,
    humidity: float,
    moisture: float,
) -> tuple[str, float, pd.DataFrame]:
    metadata = artifacts["metadata"]
    feature_columns: list[str] = metadata.get("feature_columns", DEFAULT_FEATURE_COLUMNS)

    row = {
        "Temperature": temperature,
        "Humidity": humidity,
        "Moisture": moisture,
        "Soil Type": int(artifacts["soil_encoder"].transform([soil_type])[0]),
        "Crop Type": int(artifacts["crop_encoder"].transform([crop_type])[0]),
        "Nitrogen": nitrogen,
        "Potassium": potassium,
        "Phosphorus": phosphorus,
    }
    X_input = pd.DataFrame([row])[feature_columns]

    model = artifacts["model"]
    fert_encoder = artifacts["fertilizer_encoder"]

    probs = np.asarray(model.predict_proba(X_input)[0], dtype=np.float64)
    best_idx = int(np.argmax(probs))
    recommended = str(fert_encoder.inverse_transform([best_idx])[0])
    confidence = float(probs[best_idx])

    scores_df = (
        pd.DataFrame({"Fertilizer": fert_encoder.classes_, "Probability": probs})
        .sort_values("Probability", ascending=False)
        .reset_index(drop=True)
    )
    return recommended, confidence, scores_df


def main() -> None:
    st.set_page_config(
        page_title="Two-Stage Fertilizer Recommendation System",
        page_icon="🌱",
        layout="wide",
    )

    st.title("Two-Stage Fertilizer Recommendation System")
    st.caption(
        "Stage 1 identifies the crop from an uploaded photo using MobileNetV2. "
        "Stage 2 passes the detected crop and soil readings into a Random Forest model to recommend a fertilizer."
    )

    fert_artifacts = None
    vision_artifacts = None
    fert_error = None
    vision_error = None

    try:
        fert_artifacts = load_fertilizer_artifacts()
    except Exception as exc:
        fert_error = str(exc)

    try:
        vision_artifacts = load_vision_artifacts()
    except Exception as exc:
        vision_error = str(exc)

    if fert_error:
        st.error(f"Stage 2 unavailable: {fert_error}")
    if vision_error:
        st.warning(f"Stage 1 unavailable: {vision_error}")

    left_col, right_col = st.columns([1, 1.15], gap="large")

    with left_col:
        st.subheader("1. Upload Crop Image")
        uploaded_file = st.file_uploader(
            "Choose a crop image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Supported classes depend on the folders used to train models/crop_model.h5.",
        )

        uploaded_image: Image.Image | None = None
        if uploaded_file is not None:
            uploaded_image = Image.open(uploaded_file).convert("RGB")
            st.image(uploaded_image, caption="Uploaded Crop Image", use_container_width=True)

        st.subheader("2. Enter Soil & Environmental Readings")
        soil_options = (
            fert_artifacts["soil_encoder"].classes_.tolist()
            if fert_artifacts is not None
            else ["Black", "Clayey", "Loamy", "Red", "Sandy"]
        )
        soil_type = st.selectbox("Soil Type", options=soil_options)

        c1, c2, c3 = st.columns(3)
        with c1:
            nitrogen = st.number_input("Nitrogen (N)", min_value=0, max_value=200, value=20, step=1)
        with c2:
            phosphorus = st.number_input("Phosphorus (P)", min_value=0, max_value=200, value=20, step=1)
        with c3:
            potassium = st.number_input("Potassium (K)", min_value=0, max_value=200, value=10, step=1)

        c4, c5, c6 = st.columns(3)
        with c4:
            temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=55.0, value=30.0, step=0.5)
        with c5:
            humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=60.0, step=1.0)
        with c6:
            moisture = st.number_input("Moisture (%)", min_value=0.0, max_value=100.0, value=40.0, step=1.0)

        if fert_artifacts and fert_artifacts["metadata"].get("feature_ranges"):
            ranges = fert_artifacts["metadata"]["feature_ranges"]
            range_text = " | ".join(
                f"{col}: {vals['min']:.0f}–{vals['max']:.0f}" for col, vals in ranges.items()
            )
            st.caption(f"Training data ranges — {range_text}")

    with right_col:
        st.subheader("Stage 1: Crop Detection")
        detected_crop: str | None = None
        detected_confidence: float | None = None

        if uploaded_image is None:
            st.info("Upload a crop image on the left to detect the crop and run the recommendation pipeline.")
        elif vision_artifacts is None:
            st.warning("Stage 1 vision model is not loaded yet.")
        else:
            with st.spinner("Detecting crop from image..."):
                detected_crop, detected_confidence, crop_scores = predict_crop(
                    uploaded_image, vision_artifacts
                )

            m1, m2 = st.columns(2)
            m1.metric("Detected Crop", detected_crop)
            m2.metric("Confidence Score", f"{detected_confidence * 100:.2f}%")
            st.progress(min(max(detected_confidence, 0.0), 1.0))

            if detected_confidence < 0.50:
                st.warning(
                    "Low detection confidence (< 50%). Consider uploading a clearer image "
                    "or overriding the Crop Type below."
                )

            with st.expander("View all crop detection probabilities"):
                chart_df = crop_scores.set_index("Crop")["Confidence"]
                st.bar_chart(chart_df)
                st.dataframe(
                    crop_scores.assign(Confidence=crop_scores["Confidence"].map(lambda v: f"{v * 100:.2f}%")),
                    hide_index=True,
                    use_container_width=True,
                )

        st.divider()
        st.subheader("Stage 2: Fertilizer Recommendation")

        if fert_artifacts is None:
            st.info("Train Stage 2 first (`python train_fertilizer.py`) to generate fertilizer recommendations.")
            return

        valid_crops: list[str] = fert_artifacts["crop_encoder"].classes_.tolist()
        selected_crop: str | None = None

        if detected_crop is not None:
            mapped_crop = map_crop_to_dataset(detected_crop, valid_crops)
            if mapped_crop is not None:
                selected_crop = mapped_crop
                if mapped_crop.lower() != detected_crop.lower():
                    st.caption(
                        f"Mapped detected crop `{detected_crop}` → dataset Crop Type `{mapped_crop}`."
                    )
                else:
                    st.caption(
                        f"Automatically passed detected crop `{mapped_crop}` to the Random Forest model."
                    )
                with st.expander("Override Crop Type (optional)"):
                    override_crop = st.selectbox(
                        "Use a different Crop Type",
                        options=valid_crops,
                        index=valid_crops.index(mapped_crop),
                        key="override_crop_mapped",
                    )
                    selected_crop = override_crop
            else:
                st.warning(
                    f"Detected crop **`{detected_crop}`** is not present in the fertilizer training dataset. "
                    "Select a supported Crop Type below to generate a Stage 2 recommendation."
                )
                selected_crop = st.selectbox(
                    "Fallback Crop Type",
                    options=valid_crops,
                    key="fallback_crop_unmapped",
                )
        else:
            st.caption("Waiting for Stage 1 crop detection (or select a Crop Type manually if needed).")
            if st.checkbox("Predict manually without an image"):
                selected_crop = st.selectbox("Crop Type", options=valid_crops, key="manual_crop")

        if selected_crop is not None:
            recommended, fert_conf, fert_scores = predict_fertilizer(
                artifacts=fert_artifacts,
                crop_type=selected_crop,
                soil_type=soil_type,
                nitrogen=nitrogen,
                phosphorus=phosphorus,
                potassium=potassium,
                temperature=temperature,
                humidity=humidity,
                moisture=moisture,
            )

            st.success(f"### Recommended Fertilizer: **{recommended}**")
            r1, r2, r3 = st.columns(3)
            r1.metric("Crop Type Used", selected_crop)
            r2.metric("Soil Type", soil_type)
            r3.metric("Model Probability", f"{fert_conf * 100:.1f}%")

            st.caption("Fertilizer probability distribution")
            st.bar_chart(fert_scores.set_index("Fertilizer")["Probability"])

            with st.expander("Pipeline inputs & full fertilizer probabilities"):
                st.write(
                    {
                        "Detected Crop (Stage 1)": detected_crop or "Manual override",
                        "Crop Type (Stage 2)": selected_crop,
                        "Soil Type": soil_type,
                        "Nitrogen": nitrogen,
                        "Phosphorus": phosphorus,
                        "Potassium": potassium,
                        "Temperature": temperature,
                        "Humidity": humidity,
                        "Moisture": moisture,
                    }
                )
                st.dataframe(
                    fert_scores.assign(
                        Probability=fert_scores["Probability"].map(lambda v: f"{v * 100:.2f}%")
                    ),
                    hide_index=True,
                    use_container_width=True,
                )

            test_acc = fert_artifacts["metadata"].get("test_accuracy")
            if test_acc is not None and test_acc < 0.25:
                st.caption(
                    f"Note: The Stage 2 model achieved {test_acc * 100:.2f}% held-out accuracy on "
                    "the provided dataset, indicating nearly uniform/synthetic target labels. "
                    "Replace `data/fertilizer.csv` with agronomic field data for production accuracy."
                )


if __name__ == "__main__":
    main()
