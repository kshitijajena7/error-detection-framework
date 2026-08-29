import os
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageDraw

from dog_breed_data_loader import load_data, CLASS_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "dog_breed")
OUT_DIR = os.path.join(RESULTS, "top10_failure_analysis")

os.makedirs(OUT_DIR, exist_ok=True)

PRED_FILE = os.path.join(
    RESULTS, "predictions_full.csv"
)

TAX_FILE = os.path.join(
    RESULTS, "categorised_failures.csv"
)

MODEL_FILE = os.path.join(
    ROOT, "models", "dog_breed_cnn_targeted.h5"
)

print("=" * 70)
print("DOG BREED TOP 10 FAILURE ANALYSIS")
print("=" * 70)

# --------------------------------------------------
# LOAD
# --------------------------------------------------

_, _, _, _, x_test, y_test = load_data()

pred_df = pd.read_csv(PRED_FILE)
tax_df = pd.read_csv(TAX_FILE)

# Keep failures only
failures = pred_df[
    pred_df["correct"].astype(str).str.lower() == "false"
].copy()

# --------------------------------------------------
# FIND CONFIDENCE COLUMN
# --------------------------------------------------

confidence_col = "confidence"

if confidence_col not in failures.columns:
    raise ValueError(
        "confidence column not found in predictions_full.csv"
    )

# Worst = highest-confidence wrong predictions
failures[confidence_col] = pd.to_numeric(
    failures[confidence_col],
    errors="coerce"
)

failures = failures.sort_values(
    confidence_col,
    ascending=False
).head(10)

print("\nTOP 10 REMAINING FAILURES")
print("-" * 70)

for _, row in failures.iterrows():

    print(
        f"Sample {int(row['sample_index'])} | "
        f"Actual: {row['actual_class']} | "
        f"Predicted: {row['predicted_class']} | "
        f"Confidence: {float(row['confidence']):.2%}"
    )

# --------------------------------------------------
# TAXONOMY
# --------------------------------------------------

category_map = {}

if "sample_index" in tax_df.columns:

    for _, row in tax_df.iterrows():

        category_map[
            int(row["sample_index"])
        ] = row.get(
            "error_category",
            "Unknown"
        )

# --------------------------------------------------
# MODEL
# --------------------------------------------------

model = tf.keras.models.load_model(
    MODEL_FILE,
    compile=False
)

# --------------------------------------------------
# CREATE INDIVIDUAL PROOFS
# --------------------------------------------------

for rank, (_, row) in enumerate(
    failures.iterrows(),
    start=1
):

    sample = int(row["sample_index"])

    actual = str(row["actual_class"])
    predicted = str(row["predicted_class"])
    confidence = float(row["confidence"])

    category = category_map.get(
        sample,
        "Unknown"
    )

    # Original image
    image = Image.fromarray(
        np.uint8(
            np.clip(
                x_test[sample] * 255,
                0,
                255
            )
        )
    ).convert("RGB")

    # Prediction from current targeted model
    probability = model.predict(
        x_test[sample:sample + 1],
        verbose=0
    )[0]

    model_prediction = CLASS_NAMES[
        int(np.argmax(probability))
    ]

    model_confidence = float(
        np.max(probability)
    )

    # --------------------------------------------------
    # CREATE IMAGE
    # --------------------------------------------------

    W = 800
    H = 850

    canvas = Image.new(
        "RGB",
        (W, H),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    text = (
        f"TOP FAILURE #{rank}\n"
        f"\n"
        f"Sample Index       : {sample}\n"
        f"Actual Breed       : {actual}\n"
        f"Wrong Prediction   : {predicted}\n"
        f"Original Confidence: {confidence:.2%}\n"
        f"Error Category     : {category}\n"
        f"\n"
        f"CURRENT MODEL CHECK\n"
        f"Prediction         : {model_prediction}\n"
        f"Confidence         : {model_confidence:.2%}\n"
        f"\n"
        f"STATUS: FAILURE REQUIRES TARGETED ANALYSIS"
    )

    draw.multiline_text(
        (20, 20),
        text,
        fill="black",
        spacing=8
    )

    image = image.resize(
        (600, 600),
        Image.Resampling.LANCZOS
    )

    canvas.paste(
        image,
        (100, 230)
    )

    output = os.path.join(
        OUT_DIR,
        f"failure_{rank}_sample_{sample:03d}.png"
    )

    canvas.save(
        output,
        dpi=(150, 150)
    )

    print(
        f"[SAVED] {output}"
    )

# --------------------------------------------------
# CSV
# --------------------------------------------------

csv_output = os.path.join(
    OUT_DIR,
    "top10_failures.csv"
)

failures[
    [
        "sample_index",
        "actual_class",
        "predicted_class",
        "confidence"
    ]
].assign(
    error_category=[
        category_map.get(
            int(x),
            "Unknown"
        )
        for x in failures["sample_index"]
    ]
).to_csv(
    csv_output,
    index=False
)

print("\n" + "=" * 70)
print("TOP 10 FAILURE ANALYSIS COMPLETED")
print("=" * 70)

print(
    f"Failures analysed : {len(failures)}"
)

print(
    f"Images saved      : {OUT_DIR}"
)

print(
    f"CSV saved         : {csv_output}"
)