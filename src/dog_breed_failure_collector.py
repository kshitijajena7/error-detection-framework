"""
dog_breed_failure_collector.py

Generates predictions for the 149-image dog-breed test set
using the trained dog-breed CNN.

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

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "dog_breed"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "predictions_full.csv"
)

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


def load_data():
    print("[INFO] Loading dog-breed test data...")

    x_test = np.load(
        os.path.join(PROCESSED_DIR, "x_test.npy")
    )

    y_test = np.load(
        os.path.join(PROCESSED_DIR, "y_test.npy")
    ).flatten()

    print(f"[INFO] Test samples: {len(x_test)}")
    print(f"[INFO] Image shape: {x_test.shape[1:]}")

    return x_test, y_test


def load_model():
    print("\n[INFO] Loading trained dog-breed model...")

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


def generate_predictions(model, x_test, y_test):

    print("\n[INFO] Generating predictions...")

    probabilities = model.predict(
        x_test,
        verbose=1
    )

    predicted_indices = np.argmax(
        probabilities,
        axis=1
    )

    confidence = np.max(
        probabilities,
        axis=1
    )

    sorted_probabilities = np.sort(
        probabilities,
        axis=1
    )

    margin = (
        sorted_probabilities[:, -1]
        - sorted_probabilities[:, -2]
    )

    actual_classes = [
        CLASS_NAMES[index]
        for index in y_test
    ]

    predicted_classes = [
        CLASS_NAMES[index]
        for index in predicted_indices
    ]

    correct = (
        y_test == predicted_indices
    )

    data = {
        "sample_index": np.arange(len(y_test)),

        "actual_index": y_test,

        "actual_class": actual_classes,

        "predicted_index": predicted_indices,

        "predicted_class": predicted_classes,

        "confidence": confidence,

        "margin": margin,

        "correct": correct,
    }

    # Add probability for every dog breed.
    for index, class_name in enumerate(CLASS_NAMES):

        data[f"prob_{class_name}"] = (
            probabilities[:, index]
        )

    df = pd.DataFrame(data)

    return df


def print_summary(df):

    total = len(df)

    correct = int(
        df["correct"].sum()
    )

    failures = total - correct

    accuracy = correct / total

    print("\n" + "=" * 60)
    print("DOG BREED PREDICTION SUMMARY")
    print("=" * 60)

    print(f"Total test samples     : {total}")
    print(f"Correct predictions    : {correct}")
    print(f"Misclassified samples  : {failures}")
    print(
        f"Accuracy               : "
        f"{accuracy:.4f} ({accuracy * 100:.2f}%)"
    )

    print("\nMisclassified samples:")

    failed = df.loc[
        ~df["correct"]
    ]

    if failed.empty:

        print("  None")

    else:

        for _, row in failed.iterrows():

            print(
                f"  Sample {int(row['sample_index']):3d} | "
                f"Actual: {row['actual_class']:20s} | "
                f"Predicted: {row['predicted_class']:20s} | "
                f"Confidence: {row['confidence']:.4f}"
            )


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


def main():

    print("\n" + "=" * 60)
    print("DOG BREED FAILURE / PREDICTION COLLECTION")
    print("=" * 60)

    x_test, y_test = load_data()

    model = load_model()

    df = generate_predictions(
        model,
        x_test,
        y_test
    )

    print_summary(df)

    save_predictions(df)

    print("\n" + "=" * 60)
    print("DOG BREED PREDICTION COLLECTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()