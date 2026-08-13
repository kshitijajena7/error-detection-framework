"""
dog_breed_gradcam.py
Grad-CAM failure analysis for the 967-image dog-breed dataset.
"""

import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model


SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "dog_processed")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "dog_breed_cnn.h5")

PREDICTIONS_PATH = os.path.join(
    PROJECT_ROOT, "results", "dog_breed", "predictions_full.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT, "results", "figures", "dog_breeds", "gradcam"
)

SUMMARY_DIR = os.path.join(PROJECT_ROOT, "results", "dog_breed")

CLASS_NAMES_DEFAULT = [
    "Beagle", "Boxer", "Bulldog", "Dachshund",
    "German_Shepherd", "Golden_Retriever",
    "Labrador_Retriever", "Poodle", "Rottweiler",
    "Yorkshire_Terrier"
]


def load_processed_test_data():
    print("[INFO] Loading processed dog-breed test data...")

    x_path = os.path.join(DATA_DIR, "x_test.npy")
    y_path = os.path.join(DATA_DIR, "y_test.npy")
    c_path = os.path.join(DATA_DIR, "class_names.npy")

    if not os.path.exists(x_path):
        raise FileNotFoundError(
            f"Missing: {x_path}\n"
            "Run: python src\dog_breed_data_loader.py"
        )

    x_test = np.load(x_path)
    y_test = np.load(y_path).flatten()

    if os.path.exists(c_path):
        class_names = np.load(c_path, allow_pickle=True).tolist()
        class_names = [str(x) for x in class_names]
    else:
        class_names = CLASS_NAMES_DEFAULT

    print(f"[INFO] Test samples: {len(x_test)}")
    print(f"[INFO] Image shape: {x_test.shape[1:]}")

    return x_test, y_test, class_names


def load_dog_breed_model():
    print("[INFO] Loading trained dog-breed model...")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Run: python src\dog_breed_model.py"
        )

    model = load_model(MODEL_PATH, compile=False)

    # Explicitly build/call the model.
    # This is important for Keras Sequential models loaded from H5.
    dummy = tf.zeros((1, 128, 128, 3), dtype=tf.float32)
    model(dummy, training=False)

    print("[INFO] Model loaded")
    return model


def find_last_conv_layer(model):
    conv_layers = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]

    if not conv_layers:
        raise ValueError("No Conv2D layer found in model.")

    layer = conv_layers[-1]
    print(f"[INFO] Grad-CAM layer: {layer.name}")
    return layer


def compute_gradcam(model, image, class_index, last_conv_layer):
    """
    Grad-CAM implementation that executes the Sequential model
    layer-by-layer inside one GradientTape.

    This avoids model.output graph-disconnection problems.
    """

    image_tensor = tf.convert_to_tensor(
        image[np.newaxis, ...],
        dtype=tf.float32
    )

    target_index = None

    for i, layer in enumerate(model.layers):
        if layer.name == last_conv_layer.name:
            target_index = i
            break

    if target_index is None:
        raise ValueError(
            f"Layer {last_conv_layer.name} not found in model."
        )

    with tf.GradientTape() as tape:
        x = image_tensor
        conv_outputs = None

        for i, layer in enumerate(model.layers):
            x = layer(x, training=False)

            if i == target_index:
                conv_outputs = x

        predictions = x

        if conv_outputs is None:
            raise RuntimeError(
                "Could not capture target convolutional output."
            )

        class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, conv_outputs)

    if gradients is None:
        raise RuntimeError(
            "Gradients could not be calculated."
        )

    pooled_gradients = tf.reduce_mean(
        gradients, axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    max_value = tf.reduce_max(heatmap)

    if float(max_value) > 0:
        heatmap = heatmap / max_value

    return heatmap.numpy()


def resize_heatmap(heatmap, height, width):
    heatmap_tensor = tf.convert_to_tensor(
        heatmap[..., np.newaxis],
        dtype=tf.float32
    )

    resized = tf.image.resize(
        heatmap_tensor,
        (height, width),
        method="bilinear"
    )

    return tf.squeeze(resized, axis=-1).numpy()


def save_gradcam_figure(
    image,
    heatmap,
    actual_class,
    predicted_class,
    confidence,
    sample_index,
    output_path
):
    image_display = np.clip(image, 0, 1)

    heatmap = resize_heatmap(
        heatmap,
        image.shape[0],
        image.shape[1]
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(13, 4)
    )

    axes[0].imshow(image_display)
    axes[0].set_title(
        f"Original\nActual: {actual_class}"
    )
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Grad-CAM")
    axes[1].axis("off")

    axes[2].imshow(image_display)
    axes[2].imshow(
        heatmap,
        cmap="jet",
        alpha=0.45
    )
    axes[2].set_title(
        f"Overlay\nPredicted: {predicted_class}\n"
        f"Confidence: {confidence:.4f}"
    )
    axes[2].axis("off")

    fig.suptitle(
        f"Dog Breed Failure - Sample {sample_index}",
        fontsize=14
    )

    plt.tight_layout()
    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )
    plt.close(fig)


def find_column(df, candidates):
    lower = {str(c).lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]

    return None


def load_predictions():
    print("[INFO] Loading prediction results...")

    if not os.path.exists(PREDICTIONS_PATH):
        raise FileNotFoundError(
            f"Predictions file not found: {PREDICTIONS_PATH}\n"
            "Run: python src\dog_breed_failure_collector.py"
        )

    df = pd.read_csv(PREDICTIONS_PATH)
    print(f"[INFO] Total predictions: {len(df)}")
    return df


def get_failure_rows(df):
    actual_col = find_column(
        df,
        ["actual_class", "actual", "true_class", "actual_breed"]
    )

    predicted_col = find_column(
        df,
        [
            "predicted_class",
            "predicted",
            "prediction",
            "pred_class",
            "predicted_breed"
        ]
    )

    confidence_col = find_column(
        df,
        [
            "confidence",
            "prediction_confidence",
            "predicted_confidence",
            "max_probability"
        ]
    )

    index_col = find_column(
        df,
        ["sample_index", "index", "sample", "image_index"]
    )

    if actual_col is None or predicted_col is None:
        raise ValueError(
            f"Could not identify actual/predicted columns. "
            f"Available columns: {list(df.columns)}"
        )

    if confidence_col is None:
        raise ValueError(
            f"Could not identify confidence column. "
            f"Available columns: {list(df.columns)}"
        )

    failures = df[
        df[actual_col].astype(str)
        != df[predicted_col].astype(str)
    ].copy()

    return (
        failures,
        actual_col,
        predicted_col,
        confidence_col,
        index_col
    )


def class_to_index(class_name, class_names):
    if class_name in class_names:
        return class_names.index(class_name)

    normalized = [
        str(x).lower().replace(" ", "_")
        for x in class_names
    ]

    value = str(class_name).lower().replace(" ", "_")

    if value in normalized:
        return normalized.index(value)

    raise ValueError(
        f"Cannot map class '{class_name}' to class index."
    )


def run_gradcam():
    print("=" * 70)
    print("DOG BREED GRAD-CAM")
    print("=" * 70)

    x_test, y_test, class_names = load_processed_test_data()

    model = load_dog_breed_model()

    last_conv_layer = find_last_conv_layer(model)

    df = load_predictions()

    (
        failures,
        actual_col,
        predicted_col,
        confidence_col,
        index_col
    ) = get_failure_rows(df)

    print(f"[INFO] Actual failures: {len(failures)}")

    if len(failures) == 0:
        print("[INFO] No failures found.")
        return

    print(
        f"[INFO] Generating Grad-CAM for "
        f"{len(failures)} actual failures..."
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(SUMMARY_DIR, exist_ok=True)

    summary = []

    for failure_number, (_, row) in enumerate(
        failures.iterrows(),
        start=1
    ):
        # The collector currently saves the test-array index.
        if index_col is not None:
            try:
                sample_index = int(row[index_col])
            except (TypeError, ValueError):
                sample_index = failure_number - 1
        else:
            sample_index = failure_number - 1

        # Handle a possible one-based index safely.
        if sample_index >= len(x_test):
            if 0 <= sample_index - 1 < len(x_test):
                sample_index -= 1
            else:
                raise IndexError(
                    f"Sample index {sample_index} is outside "
                    f"the test set of {len(x_test)} samples."
                )

        actual_class = str(row[actual_col])
        predicted_class = str(row[predicted_col])
        confidence = float(row[confidence_col])

        class_index = class_to_index(
            predicted_class,
            class_names
        )

        image = x_test[sample_index]

        print(
            f"[INFO] Processing sample {sample_index}: "
            f"{actual_class} -> {predicted_class}"
        )

        heatmap = compute_gradcam(
            model=model,
            image=image,
            class_index=class_index,
            last_conv_layer=last_conv_layer
        )

        filename = (
            f"failure_{failure_number:02d}"
            f"_sample_{sample_index:03d}.png"
        )

        figure_path = os.path.join(
            OUTPUT_DIR,
            filename
        )

        save_gradcam_figure(
            image=image,
            heatmap=heatmap,
            actual_class=actual_class,
            predicted_class=predicted_class,
            confidence=confidence,
            sample_index=sample_index,
            output_path=figure_path
        )

        print(f"[SAVED] {figure_path}")

        summary.append({
            "failure_number": failure_number,
            "sample_index": sample_index,
            "actual_class": actual_class,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "figure_path": os.path.relpath(
                figure_path,
                PROJECT_ROOT
            )
        })

    summary_csv = os.path.join(
        SUMMARY_DIR,
        "dog_breed_gradcam_summary.csv"
    )

    summary_json = os.path.join(
        SUMMARY_DIR,
        "dog_breed_gradcam_summary.json"
    )

    summary_report = os.path.join(
        SUMMARY_DIR,
        "dog_breed_gradcam_report.txt"
    )

    pd.DataFrame(summary).to_csv(
        summary_csv,
        index=False
    )

    with open(
        summary_json,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            {
                "total_test_samples": len(df),
                "actual_failures": len(failures),
                "gradcam_generated": len(summary),
                "failures": summary
            },
            f,
            indent=2
        )

    with open(
        summary_report,
        "w",
        encoding="utf-8"
    ) as f:
        f.write(
            "DOG BREED GRAD-CAM FAILURE ANALYSIS\n"
            + "=" * 60
            + "\n\n"
        )

        f.write(
            f"Total test samples: {len(df)}\n"
        )
        f.write(
            f"Actual failures: {len(failures)}\n"
        )
        f.write(
            f"Grad-CAM generated: {len(summary)}\n\n"
        )

        for item in summary:
            f.write(
                f"Sample {item['sample_index']} | "
                f"Actual: {item['actual_class']} | "
                f"Predicted: {item['predicted_class']} | "
                f"Confidence: {item['confidence']:.4f}\n"
            )

    print()
    print("=" * 70)
    print("DOG BREED GRAD-CAM COMPLETED")
    print("=" * 70)
    print(f"[SAVED] {summary_csv}")
    print(f"[SAVED] {summary_json}")
    print(f"[SAVED] {summary_report}")
    print(f"[INFO] Grad-CAM figures: {len(summary)}")
    print(f"[INFO] Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_gradcam()