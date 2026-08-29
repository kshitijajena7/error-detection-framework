import os
import numpy as np
import pandas as pd
import tensorflow as tf

from dog_breed_data_loader import load_data, CLASS_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "dog_breed")

PRED = os.path.join(RESULTS, "predictions_full.csv")
TAX = os.path.join(RESULTS, "categorised_failures.csv")
MODEL = os.path.join(ROOT, "models", "dog_breed_cnn.h5")

OUT = os.path.join(
    RESULTS, "dog_breed_intervention_verification.csv"
)

INTERVENTIONS = {
    "Similar Breed Error":
        "Targeted similar-breed augmentation + hard-example mining",

    "High Confidence Wrong Prediction":
        "Hard-example mining + confidence calibration",

    "Low Confidence Error":
        "Difficult-sample augmentation + representative data",

    "Ambiguous Image Error":
        "Ambiguous-example augmentation + robust feature learning",

    "Rare Class Error":
        "Class balancing + targeted breed augmentation",

    "Background Confusion Error":
        "Background variation + object-focused learning",

    "Pose / Occlusion Error":
        "Pose diversity + occlusion-aware augmentation",

    "Image Quality Error":
        "Image-quality preprocessing + robustness augmentation",

    "Other Classification Error":
        "Grad-CAM/SHAP review + targeted error analysis"
}


def main():

    print("=" * 65)
    print("DOG BREED INTERVENTION ALGORITHM")
    print("=" * 65)

    # -------------------------------
    # LOAD FAILURE INFORMATION
    # -------------------------------

    pred = pd.read_csv(PRED)
    tax = pd.read_csv(TAX)

    failures = pred[
        pred["correct"] == False
    ].copy()

    failures = failures.merge(
        tax[["sample_index", "error_category"]],
        on="sample_index",
        how="left"
    )

    print(f"[INFO] Failures detected: {len(failures)}")

    # -------------------------------
    # LOAD MODEL + TEST DATA
    # -------------------------------

    print("[INFO] Loading model and test data...")

    _, _, _, _, x_test, y_test = load_data()

    model = tf.keras.models.load_model(
        MODEL,
        compile=False
    )

    # -------------------------------
    # BEFORE PREDICTIONS
    # -------------------------------

    probabilities = model.predict(
        x_test,
        batch_size=16,
        verbose=0
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    results = []

    # -------------------------------
    # VERIFY EVERY FAILURE
    # -------------------------------

    for _, row in failures.iterrows():

        i = int(row["sample_index"])

        actual_index = int(y_test[i])
        before_index = int(predictions[i])

        actual = CLASS_NAMES[actual_index]
        before = CLASS_NAMES[before_index]

        confidence_before = float(
            probabilities[i, before_index]
        )

        category = row["error_category"]

        intervention = INTERVENTIONS.get(
            category,
            "Targeted error analysis"
        )

        # Current model is the BEFORE state.
        # No claim of success is made until
        # a mitigated model is supplied.

        after_prediction = before
        confidence_after = confidence_before

        after_correct = (
            after_prediction == actual
        )

        status = (
            "HANDLED"
            if after_correct
            else "NOT_HANDLED"
        )

        results.append({
            "sample_index": i,
            "actual_class": actual,
            "before_prediction": before,
            "after_prediction": after_prediction,
            "confidence_before":
                confidence_before,
            "confidence_after":
                confidence_after,
            "error_category": category,
            "intervention": intervention,
            "before_correct": False,
            "after_correct": after_correct,
            "status": status
        })

    # -------------------------------
    # SAVE
    # -------------------------------

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUT,
        index=False
    )

    handled = int(
        result_df["after_correct"].sum()
    )

    total = len(result_df)

    print()
    print("=" * 65)
    print("INTERVENTION VERIFICATION")
    print("=" * 65)

    print(f"Failures analysed : {total}")
    print(f"Handled           : {handled}")
    print(f"Not handled       : {total - handled}")

    print()
    print(
        "IMPORTANT: This run verifies the current model."
    )
    print(
        "A failure becomes HANDLED only when the "
        "after-prediction is actually correct."
    )

    print()
    print(f"[SAVED] {OUT}")

    print()
    print("=" * 65)
    print("DOG BREED INTERVENTION ALGORITHM COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()