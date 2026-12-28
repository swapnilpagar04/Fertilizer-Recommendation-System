"""Train the Stage 1 MobileNetV2 crop vision classifier (transfer learning).

Reads class folders from `data/crops/` (or falls back to `crops/`), converts
all images safely to RGB at 224x224, deduplicates identical files to avoid
train/validation leakage, applies strong training augmentation suited for small
datasets, trains a frozen MobileNetV2 backbone with a lightweight head, and saves
the model to `models/crop_model.h5` and class names to `models/classes.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models

DEFAULT_DATA_CANDIDATES = (
    Path("data/crops"),
    Path("crops"),
)
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMG_SIZE = (224, 224)
SEED = 42


def resolve_crops_dir(explicit_dir: str | None) -> Path:
    if explicit_dir:
        path = Path(explicit_dir)
        if not path.is_dir():
            raise FileNotFoundError(f"Crops directory not found: {path}")
        return path

    for candidate in DEFAULT_DATA_CANDIDATES:
        if candidate.is_dir():
            return candidate

    searched = ", ".join(str(p) for p in DEFAULT_DATA_CANDIDATES)
    raise FileNotFoundError(f"Could not find crops image directory. Searched: {searched}")


def load_image_dataset(crops_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    class_dirs = sorted([p for p in crops_dir.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    if len(class_dirs) < 2:
        raise ValueError(
            f"Expected at least 2 crop class folders inside {crops_dir}, found {len(class_dirs)}."
        )

    class_names = [d.name.strip().title() for d in class_dirs]
    seen_hashes: dict[str, Path] = {}
    images: list[np.ndarray] = []
    labels: list[int] = []
    duplicates = 0
    unreadable = 0

    for label_idx, class_dir in enumerate(class_dirs):
        files = sorted(
            [
                p
                for p in class_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            ],
            key=lambda p: str(p).lower(),
        )
        for img_path in files:
            digest = hashlib.md5(img_path.read_bytes()).hexdigest()
            if digest in seen_hashes:
                duplicates += 1
                print(
                    f"Skipping duplicate image: {img_path} "
                    f"(identical to {seen_hashes[digest]})"
                )
                continue
            seen_hashes[digest] = img_path

            try:
                with Image.open(img_path) as img:
                    img_rgb = img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
                    images.append(np.asarray(img_rgb, dtype=np.float32))
                    labels.append(label_idx)
            except Exception as exc:
                unreadable += 1
                print(f"Skipping unreadable image {img_path}: {exc}")

    if not images:
        raise ValueError(f"No readable images found in {crops_dir}.")

    print(
        f"Loaded {len(images)} unique RGB images across {len(class_names)} classes "
        f"(skipped {duplicates} duplicate(s), {unreadable} unreadable)."
    )
    print(f"Classes: {class_names}")

    return np.stack(images, axis=0), np.asarray(labels, dtype=np.int32), class_names


def augment_image(img: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, max_delta=25.0)
    img = tf.image.random_contrast(img, lower=0.8, upper=1.2)
    img = tf.image.random_saturation(img, lower=0.8, upper=1.2)
    # Random zoom/crop between 80% and 100% of original dimensions.
    crop_frac = tf.random.uniform([], minval=0.8, maxval=1.0)
    crop_h = tf.cast(tf.round(crop_frac * float(IMG_SIZE[0])), tf.int32)
    crop_w = tf.cast(tf.round(crop_frac * float(IMG_SIZE[1])), tf.int32)
    img = tf.image.random_crop(img, size=[crop_h, crop_w, 3])
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.clip_by_value(img, 0.0, 255.0)
    return img, label


def build_tf_dataset(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    training: bool,
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if training:
        ds = ds.shuffle(buffer_size=len(X), seed=SEED, reshuffle_each_iteration=True)
        ds = ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_model(num_classes: int) -> tf.keras.Model:
    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="image_input")
    # MobileNetV2 expects inputs scaled to [-1, 1]. Using Rescaling instead of
    # Lambda(preprocess_input) ensures portable .h5 saving/loading in Keras 3.
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(inputs)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.3, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="crop_predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="mobilenetv2_crop_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(
    crops_dir: Path,
    models_dir: Path,
    epochs: int,
    batch_size: int,
    val_split: float,
) -> None:
    tf.keras.utils.set_random_seed(SEED)
    X, y, class_names = load_image_dataset(crops_dir)

    unique_classes, counts = np.unique(y, return_counts=True)
    if len(unique_classes) < len(class_names):
        raise ValueError("One or more crop class folders contain no valid images.")

    min_count = int(counts.min())
    print("Per-class unique image counts:", dict(zip(class_names, counts.tolist())))

    if min_count >= 2:
        n_val = max(len(class_names), int(round(len(X) * val_split)))
        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=n_val,
            random_state=SEED,
            stratify=y,
        )
        print(f"Stratified split: {len(X_train)} train, {len(X_val)} validation images.")
        val_ds = build_tf_dataset(X_val, y_val, batch_size=batch_size, training=False)
    else:
        print("Warning: At least one class has <2 images; training without validation split.")
        X_train, y_train = X, y
        val_ds = None

    train_ds = build_tf_dataset(X_train, y_train, batch_size=batch_size, training=True)

    model = build_model(num_classes=len(class_names))
    callbacks: list[tf.keras.callbacks.Callback] = []
    if val_ds is not None:
        callbacks.extend(
            [
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=6,
                    restore_best_weights=True,
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=3,
                    min_lr=1e-5,
                ),
            ]
        )

    print(f"Training MobileNetV2 crop classifier for up to {epochs} epochs...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    if val_ds is not None:
        val_loss, val_acc = model.evaluate(val_ds, verbose=0)
        print(f"\nValidation Loss: {val_loss:.4f} | Validation Accuracy: {val_acc * 100:.2f}%")

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "crop_model.h5"
    classes_path = models_dir / "classes.json"

    model.save(model_path)
    classes_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    model_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"Saved model ({model_mb:.2f} MB) -> {model_path}")
    print(f"Saved class names -> {classes_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 MobileNetV2 crop image classifier.")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing crop class subfolders.")
    parser.add_argument("--models-dir", type=str, default="models", help="Output directory for model artifacts.")
    parser.add_argument("--epochs", type=int, default=20, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size.")
    parser.add_argument("--val-split", type=float, default=0.2, help="Fraction of images reserved for validation.")
    args = parser.parse_args()

    crops_dir = resolve_crops_dir(args.data_dir)
    train(
        crops_dir=crops_dir,
        models_dir=Path(args.models_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_split=args.val_split,
    )


if __name__ == "__main__":
    main()
