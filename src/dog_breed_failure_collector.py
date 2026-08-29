"""
dog_breed_failure_collector.py

Generates predictions for the current 90-image dog-breed test set
using the trained dog-breed CNN.

Dataset:
    6 dog breeds
    90 test images
    128 x 128 x 3

Output:
    results/dog_breed/predictions_full.csv
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)


# ---------------------------------------------------------------
# CURRENT DOG-BREED PROCESSED DATA
# ---------------------------------------------------------------

PROCESSED_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "dog_breed_processed"
)


MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "dog_breed_cnn.h5"
)


OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "dog_breed"
)


OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "predictions_full.csv"
)


# ---------------------------------------------------------------
# CURRENT 6 CLASSES
# ---------------------------------------------------------------

CLASS_NAMES = [
    "Alaskan_Malamute",
    "Doberman",
    "German_Shepherd",
    "Golden_Retriever",
    "Labrador_Retriever",
    "Siberian_Husky",
]


# ---------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------

def load_data():

    print("[INFO] Loading current dog-breed test data...")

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
            f"Test images not found:\n{x_path}"
        )

    if not os.path.exists(y_path):
        raise FileNotFoundError(
            f"Test labels not found:\n{y_path}"
        )

    x_test = np.load(x_path)

    y_test = np.load(
        y_path
    ).flatten()

    print(
        f"[INFO] Test samples: {len(x_test)}"
    )

    print(
        f"[INFO] Image shape: {x_test.shape[1:]}"
    )

    print(
        f"[INFO] Classes: {CLASS_NAMES}"
    )

    # Safety check
    if len(CLASS_NAMES) != 6:
        raise ValueError(
            "CLASS_NAMES must contain exactly 6 classes."
        )

    if np.max(y_test) >= len(CLASS_NAMES):
        raise ValueError(
            f"Invalid label found in y_test. "
            f"Maximum label: {np.max(y_test)}"
        )

    return x_test, y_test


# ---------------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------------

def load_model():

    print(
        "\n[INFO] Loading trained dog-breed model..."
    )

    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print("[INFO] Model loaded")

    return model


# ---------------------------------------------------------------
# GENERATE PREDICTIONS
# ---------------------------------------------------------------

def generate_predictions(
    model,
    x_test,
    y_test
):

    print(
        "\n[INFO] Generating predictions..."
    )

    probabilities = model.predict(
        x_test,
        batch_size=32,
        verbose=1
    )

    print(
        f"[INFO] Prediction shape: "
        f"{probabilities.shape}"
    )

    # -----------------------------------------------------------
    # IMPORTANT SAFETY CHECK
    # -----------------------------------------------------------

    if probabilities.shape[1] != len(CLASS_NAMES):

        raise ValueError(
            f"Model output has "
            f"{probabilities.shape[1]} classes, "
            f"but CLASS_NAMES contains "
            f"{len(CLASS_NAMES)} classes."
        )

    # -----------------------------------------------------------
    # PREDICTED CLASS
    # -----------------------------------------------------------

    predicted_indices = np.argmax(
        probabilities,
        axis=1
    )

    confidence = np.max(
        probabilities,
        axis=1
    )

    # -----------------------------------------------------------
    # TOP-1 / TOP-2 MARGIN
    # -----------------------------------------------------------

    sorted_probabilities = np.sort(
        probabilities,
        axis=1
    )

    margin = (
        sorted_probabilities[:, -1]
        -
        sorted_probabilities[:, -2]
    )

    # -----------------------------------------------------------
    # CLASS NAMES
    # -----------------------------------------------------------

    actual_classes = [
        CLASS_NAMES[int(index)]
        for index in y_test
    ]

    predicted_classes = [
        CLASS_NAMES[int(index)]
        for index in predicted_indices
    ]

    # -----------------------------------------------------------
    # CORRECT / INCORRECT
    # -----------------------------------------------------------

    correct = (
        y_test
        ==
        predicted_indices
    )

    # -----------------------------------------------------------
    # CREATE DATAFRAME
    # -----------------------------------------------------------

    data = {

        "sample_index":
            np.arange(len(y_test)),

        "actual_index":
            y_test,

        "actual_class":
            actual_classes,

        "predicted_index":
            predicted_indices,

        "predicted_class":
            predicted_classes,

        "confidence":
            confidence,

        "margin":
            margin,

        "correct":
            correct,
    }

    # -----------------------------------------------------------
    # PROBABILITY FOR EACH CLASS
    # -----------------------------------------------------------

    for index, breed in enumerate(CLASS_NAMES):

        data[
            f"prob_{breed}"
        ] = probabilities[:, index]

    df = pd.DataFrame(data)

    return df


# ---------------------------------------------------------------
# PRINT SUMMARY
# ---------------------------------------------------------------

def print_summary(df):

    total = len(df)

    correct = int(
        df["correct"].sum()
    )

    failures = total - correct

    accuracy = (
        correct / total
        if total > 0
        else 0
    )

    print(
        "\n" + "=" * 60
    )

    print(
        "DOG BREED PREDICTION SUMMARY"
    )

    print(
        "=" * 60
    )

    print(
        f"Total test samples     : {total}"
    )

    print(
        f"Correct predictions    : {correct}"
    )

    print(
        f"Misclassified samples  : {failures}"
    )

    print(
        f"Accuracy               : "
        f"{accuracy:.4f} "
        f"({accuracy * 100:.2f}%)"
    )

    print(
        "\nMisclassified samples:"
    )

    failed = df.loc[
        ~df["correct"]
    ]

    if failed.empty:

        print(
            "  None"
        )

    else:

        for _, row in failed.iterrows():

            print(
                f"  Sample "
                f"{int(row['sample_index']):3d} | "
                f"Actual: "
                f"{row['actual_class']:20s} | "
                f"Predicted: "
                f"{row['predicted_class']:20s} | "
                f"Confidence: "
                f"{row['confidence']:.4f}"
            )


# ---------------------------------------------------------------
# SAVE
# ---------------------------------------------------------------

def save_predictions(df):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"\n[SAVED] {OUTPUT_FILE}"
    )

    print(
        f"[INFO] Rows saved: {len(df)}"
    )


# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------

def main():

    print(
        "\n" + "=" * 60
    )

    print(
        "DOG BREED FAILURE / PREDICTION COLLECTION"
    )

    print(
        "=" * 60
    )

    x_test, y_test = load_data()

    model = load_model()

    df = generate_predictions(
        model,
        x_test,
        y_test
    )

    print_summary(
        df
    )

    save_predictions(
        df
    )

    print(
        "\n" + "=" * 60
    )

    print(
        "DOG BREED PREDICTION COLLECTION COMPLETED"
    )

    print(
        "=" * 60
    )


if __name__ == "__main__":
    main()