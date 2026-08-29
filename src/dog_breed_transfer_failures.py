import os
import numpy as np
import pandas as pd
import tensorflow as tf

from dog_breed_data_loader import load_data, CLASS_NAMES


# ============================================================
# PATHS
# ============================================================

ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    ROOT,
    "models",
    "dog_breed_cnn_transfer.h5"
)

RESULT_DIR = os.path.join(
    ROOT,
    "results",
    "dog_breed",
    "transfer_learning_failures"
)

os.makedirs(
    RESULT_DIR,
    exist_ok=True
)

CSV_PATH = os.path.join(
    RESULT_DIR,
    "transfer_remaining_failures.csv"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("TRANSFER LEARNING — REMAINING FAILURE ANALYSIS")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

print("\n[INFO] Loading test data...")

(
    x_train,
    y_train,
    x_val,
    y_val,
    x_test,
    y_test
) = load_data()

print(
    "Test samples:",
    len(y_test)
)

print(
    "Classes:",
    CLASS_NAMES
)


# ============================================================
# LOAD SAVED TRANSFER MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Transfer model not found:\n{MODEL_PATH}"
    )

print(
    "\n[INFO] Loading saved transfer model..."
)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)


# ============================================================
# PREDICTION
# ============================================================

print(
    "\n[INFO] Predicting on untouched test set..."
)

probabilities = model.predict(
    x_test,
    batch_size=16,
    verbose=0
)

predicted_indices = np.argmax(
    probabilities,
    axis=1
)

confidence = np.max(
    probabilities,
    axis=1
)

actual_indices = y_test.astype(int)

correct = (
    predicted_indices == actual_indices
)


# ============================================================
# REMAINING FAILURES
# ============================================================

failure_indices = np.where(
    ~correct
)[0]

print("\n" + "=" * 70)
print("REMAINING FAILURES")
print("=" * 70)

print(
    "Failures:",
    len(failure_indices)
)


# ============================================================
# CREATE FAILURE TABLE
# ============================================================

rows = []

for i in failure_indices:

    actual = CLASS_NAMES[
        actual_indices[i]
    ]

    predicted = CLASS_NAMES[
        predicted_indices[i]
    ]

    row = {
        "sample_index": int(i),
        "actual_class": actual,
        "predicted_class": predicted,
        "confidence": float(
            confidence[i]
        )
    }

    # Save all class probabilities
    for class_index, class_name in enumerate(
        CLASS_NAMES
    ):
        row[
            "prob_" + class_name
        ] = float(
            probabilities[i][class_index]
        )

    rows.append(row)


failures_df = pd.DataFrame(rows)

failures_df = failures_df.sort_values(
    "confidence",
    ascending=False
).reset_index(
    drop=True
)


# ============================================================
# ERROR CATEGORY
# ============================================================

def categorize_error(row):

    actual = row["actual_class"]
    predicted = row["predicted_class"]
    conf = row["confidence"]

    # Similar breed pairs already important
    similar_pairs = {
        frozenset(
            ["Alaskan_Malamute", "Siberian_Husky"]
        ),
        frozenset(
            ["Doberman", "German_Shepherd"]
        ),
        frozenset(
            ["German_Shepherd", "Golden_Retriever"]
        ),
        frozenset(
            ["Golden_Retriever", "Labrador_Retriever"]
        ),
        frozenset(
            ["Labrador_Retriever", "Siberian_Husky"]
        ),
        frozenset(
            ["German_Shepherd", "Siberian_Husky"]
        )
    }

    if frozenset(
        [actual, predicted]
    ) in similar_pairs:

        if conf >= 0.80:
            return "Similar Breed + High Confidence"

        return "Similar Breed"

    if conf >= 0.80:
        return "High Confidence Wrong Prediction"

    if conf < 0.50:
        return "Low Confidence Wrong Prediction"

    return "Other Classification Error"


failures_df["error_category"] = (
    failures_df.apply(
        categorize_error,
        axis=1
    )
)


# ============================================================
# SAVE CSV
# ============================================================

failures_df.to_csv(
    CSV_PATH,
    index=False
)


# ============================================================
# PRINT ALL REMAINING FAILURES
# ============================================================

print("\n" + "-" * 70)
print("ALL REMAINING FAILURES")
print("-" * 70)

for _, row in failures_df.iterrows():

    print(
        f"\nSample {int(row['sample_index'])}"
    )

    print(
        "Actual      :",
        row["actual_class"]
    )

    print(
        "Prediction  :",
        row["predicted_class"]
    )

    print(
        "Confidence  :",
        f"{row['confidence']:.2%}"
    )

    print(
        "Category    :",
        row["error_category"]
    )


# ============================================================
# CONFUSION PAIRS
# ============================================================

print("\n" + "=" * 70)
print("REMAINING CONFUSION PAIRS")
print("=" * 70)

pairs = (
    failures_df
    .groupby(
        [
            "actual_class",
            "predicted_class"
        ]
    )
    .size()
    .reset_index(
        name="failure_count"
    )
    .sort_values(
        "failure_count",
        ascending=False
    )
)

if len(pairs) > 0:

    pairs["percentage"] = (
        pairs["failure_count"]
        / len(failures_df)
        * 100
    )

    print(
        pairs.to_string(
            index=False
        )
    )


# ============================================================
# ERROR CATEGORY SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("REMAINING ERROR CATEGORIES")
print("=" * 70)

category_counts = (
    failures_df[
        "error_category"
    ]
    .value_counts()
)

for category, count in (
    category_counts.items()
):

    percentage = (
        count
        / len(failures_df)
        * 100
    )

    print(
        f"{category:<40}"
        f"{count:>3} "
        f"({percentage:.2f}%)"
    )


# ============================================================
# TOP 5 HIGH-CONFIDENCE REMAINING FAILURES
# ============================================================

print("\n" + "=" * 70)
print("TOP 5 HIGH-CONFIDENCE REMAINING FAILURES")
print("=" * 70)

top5 = failures_df.head(5)

for _, row in top5.iterrows():

    print(
        f"Sample {int(row['sample_index'])}: "
        f"{row['actual_class']} → "
        f"{row['predicted_class']} "
        f"({row['confidence']:.2%})"
    )


# ============================================================
# SUMMARY
# ============================================================

total = len(y_test)
correct_count = int(
    correct.sum()
)

failure_count = len(
    failure_indices
)

accuracy = (
    correct_count
    / total
    * 100
)

print("\n" + "=" * 70)
print("FINAL TRANSFER MODEL STATUS")
print("=" * 70)

print(
    f"Test samples : {total}"
)

print(
    f"Correct      : {correct_count}"
)

print(
    f"Failures     : {failure_count}"
)

print(
    f"Accuracy     : {accuracy:.2f}%"
)

print(
    "\n[SAVED]",
    CSV_PATH
)

print("\n" + "=" * 70)
print("REMAINING FAILURE ANALYSIS COMPLETED")
print("=" * 70)