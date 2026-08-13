"""
dog_breed_shap.py

SHAP explainability for the dog-breed failure-analysis pipeline.

Analyzes ONLY actual misclassified test samples identified by:
    results/dog_breed/predictions_full.csv

For each failure:
    Actual breed -> Predicted breed
    SHAP attribution map
    SHAP overlay
    Summary CSV / JSON / TXT

Dataset:
    967 dog images
    10 breeds
    128 x 128 x 3
"""

import os
import sys
import json
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import tensorflow as tf

# ------------------------------------------------------------------
# PATHS
# ------------------------------------------------------------------

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# ------------------------------------------------------------------
# DOG BREED CLASS NAMES
# ------------------------------------------------------------------

CLASS_NAMES = [
    "Beagle",
    "Boxer",
    "Bulldog",
    "Dachshund",
    "German_Shepherd",
    "Golden_Retriever",
    "Labrador_Retriever",
    "Poodle",
    "Rottweiler",
    "Yorkshire_Terrier",
]

# ------------------------------------------------------------------
# OPTIONAL SHAP IMPORT
# ------------------------------------------------------------------

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


# ------------------------------------------------------------------
# PATHS
# ------------------------------------------------------------------

PROCESSED_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "dog_processed"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "dog_breed_cnn.h5"
)

PREDICTIONS_PATH = os.path.join(
    PROJECT_ROOT,
    "results",
    "dog_breed",
    "predictions_full.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "figures",
    "dog_breeds",
    "shap"
)

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "dog_breed"
)


# ------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------

def class_name(index):
    index = int(index)

    if 0 <= index < len(CLASS_NAMES):
        return CLASS_NAMES[index]

    return str(index)


def load_test_data():
    """
    Load processed dog-breed test data.
    """

    print("[INFO] Loading processed dog-breed test data...")

    x_path = os.path.join(
        PROCESSED_DIR,
        "x_test.npy"
    )

    y_path = os.path.join(
        PROCESSED_DIR,
        "y_test.npy"
    )

    if not os.path.exists(x_path):
        raise FileNotFoundError(
            f"Test data not found:\n{x_path}"
        )

    if not os.path.exists(y_path):
        raise FileNotFoundError(
            f"Test labels not found:\n{y_path}"
        )

    x_test = np.load(x_path)
    y_test = np.load(y_path)

    print(f"[INFO] Test samples: {len(x_test)}")
    print(f"[INFO] Image shape: {x_test.shape[1:]}")

    return x_test, y_test.flatten()


def load_model():
    """
    Load trained dog-breed CNN.
    """

    print("[INFO] Loading trained dog-breed model...")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    # Important for Keras Sequential models.
    dummy = np.zeros(
        (1, 128, 128, 3),
        dtype=np.float32
    )

    _ = model(dummy, training=False)

    print("[INFO] Model loaded.")

    return model


def load_predictions():
    """
    Load failure collector output.
    """

    print("[INFO] Loading prediction results...")

    if not os.path.exists(PREDICTIONS_PATH):
        raise FileNotFoundError(
            "Prediction file not found:\n"
            f"{PREDICTIONS_PATH}\n\n"
            "Run first:\n"
            "python src\\dog_breed_failure_collector.py"
        )

    import pandas as pd

    df = pd.read_csv(PREDICTIONS_PATH)

    print(f"[INFO] Total predictions: {len(df)}")

    if "correct" not in df.columns:
        raise ValueError(
            "predictions_full.csv does not contain 'correct' column."
        )

    failures = df[df["correct"] == False].copy()

    print(
        f"[INFO] Actual failures: {len(failures)}"
    )

    return df, failures


# ------------------------------------------------------------------
# SHAP
# ------------------------------------------------------------------

def compute_shap_values(
    model,
    background,
    image,
    class_index
):
    """
    Compute SHAP GradientExplainer values for one image.

    Returns:
        attribution map with shape (H, W, C)
    """

    if not SHAP_AVAILABLE:
        raise ImportError(
            "SHAP is not installed.\n"
            "Install it with:\n"
            "pip install shap"
        )

    background = np.asarray(
        background,
        dtype=np.float32
    )

    image_batch = np.asarray(
        image[np.newaxis, ...],
        dtype=np.float32
    )

    print(
        f"[INFO] Computing SHAP for "
        f"{class_name(class_index)}..."
    )

    explainer = shap.GradientExplainer(
        model,
        background
    )

    shap_values = explainer.shap_values(
        image_batch
    )

    # SHAP version compatibility.
    if isinstance(shap_values, list):

        # Older SHAP:
        # list of (N,H,W,C)
        if len(shap_values) > class_index:
            values = shap_values[class_index][0]

        else:
            raise RuntimeError(
                "Requested class index is unavailable "
                "in SHAP output."
            )

    else:

        values = np.asarray(
            shap_values
        )

        # Possible shape:
        # (N,H,W,C,K)
        if values.ndim == 5:
            values = values[0, ..., class_index]

        # Possible shape:
        # (N,H,W,C)
        elif values.ndim == 4:
            values = values[0]

        else:
            raise RuntimeError(
                f"Unexpected SHAP output shape: "
                f"{values.shape}"
            )

    return values


# ------------------------------------------------------------------
# VISUALIZATION
# ------------------------------------------------------------------

def create_shap_overlay(
    image,
    shap_values
):
    """
    Create normalized SHAP overlay.
    """

    attribution = shap_values.sum(axis=-1)

    minimum = attribution.min()
    maximum = attribution.max()

    normalized = (
        attribution - minimum
    ) / (
        maximum - minimum + 1e-8
    )

    cmap = plt.get_cmap("RdBu_r")

    heatmap = cmap(
        normalized
    )[..., :3]

    image = np.clip(
        image,
        0.0,
        1.0
    )

    overlay = (
        image * 0.60
        +
        heatmap * 0.40
    )

    return np.clip(
        overlay,
        0.0,
        1.0
    )


def save_shap_figure(
    image,
    shap_values,
    actual_index,
    predicted_index,
    sample_index,
    confidence,
    output_path
):
    """
    Save:

    Original image
    SHAP attribution
    SHAP overlay
    """

    attribution = shap_values.sum(axis=-1)

    vmax = np.max(
        np.abs(attribution)
    ) + 1e-8

    overlay = create_shap_overlay(
        image,
        shap_values
    )

    actual = class_name(actual_index)
    predicted = class_name(predicted_index)

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4)
    )

    # --------------------------------------------------------------
    # ORIGINAL
    # --------------------------------------------------------------

    axes[0].imshow(
        np.clip(image, 0, 1)
    )

    axes[0].set_title(
        f"Original\nActual: {actual}",
        fontsize=10
    )

    axes[0].axis("off")

    # --------------------------------------------------------------
    # SHAP
    # --------------------------------------------------------------

    im = axes[1].imshow(
        attribution,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax
    )

    axes[1].set_title(
        f"SHAP Attribution\nPredicted: {predicted}",
        fontsize=10
    )

    axes[1].axis("off")

    plt.colorbar(
        im,
        ax=axes[1],
        fraction=0.046,
        pad=0.04
    )

    # --------------------------------------------------------------
    # OVERLAY
    # --------------------------------------------------------------

    axes[2].imshow(
        overlay
    )

    axes[2].set_title(
        "SHAP Overlay",
        fontsize=10
    )

    axes[2].axis("off")

    # --------------------------------------------------------------
    # TITLE
    # --------------------------------------------------------------

    fig.suptitle(
        f"SHAP Failure Explanation | "
        f"Sample {sample_index} | "
        f"{actual} → {predicted} | "
        f"Confidence: {confidence:.4f}",
        fontsize=11,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------

def run_shap():

    print()
    print("=" * 65)
    print("DOG BREED SHAP EXPLAINABILITY")
    print("=" * 65)

    # --------------------------------------------------------------
    # CHECK SHAP
    # --------------------------------------------------------------

    if not SHAP_AVAILABLE:

        print(
            "\n[ERROR] SHAP is not installed."
        )

        print(
            "Install it using:"
        )

        print(
            "pip install shap"
        )

        return

    # --------------------------------------------------------------
    # CREATE OUTPUT DIRECTORY
    # --------------------------------------------------------------

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------------

    x_test, y_test = load_test_data()

    # --------------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------------
    # LOAD PREDICTIONS
    # --------------------------------------------------------------

    prediction_df, failures = load_predictions()

    if len(failures) == 0:

        print(
            "\n[INFO] No misclassified samples found."
        )

        return

    # --------------------------------------------------------------
    # GENERATE MODEL PREDICTIONS
    # --------------------------------------------------------------

    print(
        "[INFO] Generating model predictions..."
    )

    probabilities = model.predict(
        x_test,
        batch_size=32,
        verbose=1
    )

    predicted_classes = np.argmax(
        probabilities,
        axis=1
    )

    # --------------------------------------------------------------
    # BACKGROUND DATA
    # --------------------------------------------------------------

    # Use a small background set to keep CPU runtime reasonable.
    rng = np.random.default_rng(42)

    background_size = min(
        20,
        len(x_test)
    )

    background_indices = rng.choice(
        len(x_test),
        size=background_size,
        replace=False
    )

    background = x_test[
        background_indices
    ]

    print(
        f"[INFO] SHAP background images: "
        f"{len(background)}"
    )

    # --------------------------------------------------------------
    # FAILURE LOOP
    # --------------------------------------------------------------

    summary = []

    print()
    print(
        f"[INFO] Generating SHAP for "
        f"{len(failures)} actual failures..."
    )

    for failure_number, (_, row) in enumerate(
        failures.iterrows(),
        start=1
    ):

        sample_index = int(
            row["sample_index"]
        ) if "sample_index" in row else int(
            row.name
        )

        # Safety check.
        if sample_index < 0 or sample_index >= len(x_test):

            print(
                f"[WARNING] Invalid sample index: "
                f"{sample_index}"
            )

            continue

        image = x_test[
            sample_index
        ]

        actual_index = int(
            y_test[sample_index]
        )

        predicted_index = int(
            predicted_classes[sample_index]
        )

        confidence = float(
            probabilities[
                sample_index,
                predicted_index
            ]
        )

        actual = class_name(
            actual_index
        )

        predicted = class_name(
            predicted_index
        )

        print()
        print(
            f"[INFO] Processing failure "
            f"{failure_number}: "
            f"sample {sample_index}"
        )

        print(
            f"       Actual    : {actual}"
        )

        print(
            f"       Predicted : {predicted}"
        )

        print(
            f"       Confidence: {confidence:.4f}"
        )

        # ----------------------------------------------------------
        # SHAP
        # ----------------------------------------------------------

        shap_values = compute_shap_values(
            model=model,
            background=background,
            image=image,
            class_index=predicted_index
        )

        # ----------------------------------------------------------
        # SAVE FIGURE
        # ----------------------------------------------------------

        output_file = os.path.join(
            OUTPUT_DIR,
            f"failure_{failure_number:02d}_"
            f"sample_{sample_index:03d}.png"
        )

        save_shap_figure(
            image=image,
            shap_values=shap_values,
            actual_index=actual_index,
            predicted_index=predicted_index,
            sample_index=sample_index,
            confidence=confidence,
            output_path=output_file
        )

        print(
            f"[SAVED] {output_file}"
        )

        # ----------------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------------

        attribution = shap_values.sum(
            axis=-1
        )

        summary.append(
            {
                "failure_number":
                    failure_number,

                "sample_index":
                    sample_index,

                "actual_class":
                    actual,

                "predicted_class":
                    predicted,

                "confidence":
                    confidence,

                "shap_min":
                    float(attribution.min()),

                "shap_max":
                    float(attribution.max()),

                "shap_mean":
                    float(attribution.mean()),

                "shap_abs_mean":
                    float(
                        np.abs(
                            attribution
                        ).mean()
                    ),

                "figure":
                    output_file,
            }
        )

    # --------------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------------

    import pandas as pd

    summary_df = pd.DataFrame(
        summary
    )

    csv_path = os.path.join(
        RESULTS_DIR,
        "dog_breed_shap_summary.csv"
    )

    summary_df.to_csv(
        csv_path,
        index=False
    )

    print(
        f"\n[SAVED] {csv_path}"
    )

    # --------------------------------------------------------------
    # SAVE JSON
    # --------------------------------------------------------------

    json_path = os.path.join(
        RESULTS_DIR,
        "dog_breed_shap_summary.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            {
                "dataset": "Dog Breed",
                "total_test_samples":
                    int(len(x_test)),
                "total_failures":
                    int(len(failures)),
                "explained_failures":
                    int(len(summary)),
                "background_samples":
                    int(background_size),
                "explanations":
                    summary,
            },
            f,
            indent=2
        )

    print(
        f"[SAVED] {json_path}"
    )

    # --------------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------------

    report_path = os.path.join(
        RESULTS_DIR,
        "dog_breed_shap_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "DOG BREED SHAP EXPLAINABILITY REPORT\n"
        )

        f.write(
            "=" * 60 + "\n\n"
        )

        f.write(
            f"Test samples       : {len(x_test)}\n"
        )

        f.write(
            f"Actual failures    : {len(failures)}\n"
        )

        f.write(
            f"SHAP explanations  : {len(summary)}\n"
        )

        f.write(
            f"Background samples : {background_size}\n\n"
        )

        for item in summary:

            f.write(
                f"Failure {item['failure_number']}\n"
            )

            f.write(
                f"  Sample      : "
                f"{item['sample_index']}\n"
            )

            f.write(
                f"  Actual      : "
                f"{item['actual_class']}\n"
            )

            f.write(
                f"  Predicted   : "
                f"{item['predicted_class']}\n"
            )

            f.write(
                f"  Confidence  : "
                f"{item['confidence']:.4f}\n"
            )

            f.write(
                f"  SHAP |mean| : "
                f"{item['shap_abs_mean']:.6f}\n\n"
            )

    print(
        f"[SAVED] {report_path}"
    )

    # --------------------------------------------------------------
    # FINAL
    # --------------------------------------------------------------

    print()
    print("=" * 65)
    print("[SUCCESS] DOG BREED SHAP ANALYSIS COMPLETED")
    print("=" * 65)

    print(
        f"[INFO] SHAP explanations generated: "
        f"{len(summary)}"
    )

    print(
        f"[INFO] Output directory:\n"
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    run_shap()