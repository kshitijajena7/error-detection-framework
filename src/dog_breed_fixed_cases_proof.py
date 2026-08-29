import os
import fnmatch
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont

from dog_breed_data_loader import load_data, CLASS_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "dog_breed")

BASE_MODEL = os.path.join(
    ROOT, "models", "dog_breed_cnn.h5"
)

TARGET_MODEL = os.path.join(
    ROOT, "models", "dog_breed_cnn_targeted.h5"
)

PRED_FILE = os.path.join(
    RESULTS, "predictions_full.csv"
)

TAX_FILE = os.path.join(
    RESULTS, "categorised_failures.csv"
)

OUT_DIR = os.path.join(
    RESULTS, "fixed_case_proofs"
)

os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 70)
print("DOG BREED FIXED-ERROR PROOF")
print("=" * 70)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

_, _, _, _, x_test, y_test = load_data()

# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

print("\n[INFO] Loading models...")

before_model = tf.keras.models.load_model(
    BASE_MODEL,
    compile=False
)

after_model = tf.keras.models.load_model(
    TARGET_MODEL,
    compile=False
)

# --------------------------------------------------
# PREDICTIONS
# --------------------------------------------------

before_prob = before_model.predict(
    x_test,
    batch_size=16,
    verbose=0
)

after_prob = after_model.predict(
    x_test,
    batch_size=16,
    verbose=0
)

before_pred = np.argmax(before_prob, axis=1)
after_pred = np.argmax(after_prob, axis=1)

before_correct = before_pred == y_test
after_correct = after_pred == y_test

fixed = np.where(
    (~before_correct) & after_correct
)[0]

print(f"\nFixed errors: {len(fixed)}")

# --------------------------------------------------
# LOAD ERROR CATEGORIES
# --------------------------------------------------

pred_df = pd.read_csv(PRED_FILE)
tax_df = pd.read_csv(TAX_FILE)

if "error_category" not in tax_df.columns:
    raise ValueError(
        "error_category not found in categorised_failures.csv"
    )

category_df = tax_df[
    ["sample_index", "error_category"]
].drop_duplicates(
    "sample_index"
)

# --------------------------------------------------
# INTERVENTION TEXT
# --------------------------------------------------

INTERVENTIONS = {
    "Similar Breed Error":
        "Targeted similar-breed augmentation + hard-example mining",

    "High Confidence Wrong Prediction":
        "Hard-example mining + confidence calibration",

    "Low Confidence Error":
        "Difficult-sample augmentation + representative training data",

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

# --------------------------------------------------
# FIND EXPLANATION IMAGES
# --------------------------------------------------

def find_image(kind, sample):

    patterns = [
        f"*test_{sample:03d}.png",
        f"*sample_{sample:03d}.png",
        f"*test_{sample:02d}.png",
        f"*sample_{sample:02d}.png"
    ]

    matches = []

    for root, dirs, files in os.walk(RESULTS):

        for name in files:

            if "shap_old" in root.lower():
                continue

            if not name.lower().endswith(".png"):
                continue

            if not any(
                fnmatch.fnmatch(name, p)
                for p in patterns
            ):
                continue

            path = os.path.join(root, name)
            low = path.lower()

            if kind == "gradcam" and "gradcam" in low:
                matches.append(path)

            elif kind == "shap" and "shap" in low:
                matches.append(path)

    return matches[0] if matches else None


# --------------------------------------------------
# CREATE PROOF IMAGES
# --------------------------------------------------

created = 0
fixed_rows = []

for rank, sample in enumerate(fixed, 1):

    actual = CLASS_NAMES[int(y_test[sample])]
    before = CLASS_NAMES[int(before_pred[sample])]
    after = CLASS_NAMES[int(after_pred[sample])]

    confidence_before = float(
        before_prob[sample, before_pred[sample]]
    )

    confidence_after = float(
        after_prob[sample, after_pred[sample]]
    )

    # Get actual category from taxonomy
    category_match = category_df[
        category_df["sample_index"] == sample
    ]

    if not category_match.empty:
        category = str(
            category_match.iloc[0]["error_category"]
        )
    else:
        category = "Classification Error"

    intervention = INTERVENTIONS.get(
        category,
        "Targeted error analysis"
    )

    # Original test image
    original = Image.fromarray(
        np.uint8(
            np.clip(
                x_test[sample] * 255,
                0,
                255
            )
        )
    ).convert("RGB")

    grad = find_image(
        "gradcam",
        sample
    )

    shap = find_image(
        "shap",
        sample
    )

    # --------------------------------------------------
    # IMAGE PANELS
    # --------------------------------------------------

    panels = [
        ("ORIGINAL TEST IMAGE", original)
    ]

    if grad:
        panels.append(
            (
                "GRAD-CAM EVIDENCE",
                Image.open(grad).convert("RGB")
            )
        )

    if shap:
        panels.append(
            (
                "SHAP EVIDENCE",
                Image.open(shap).convert("RGB")
            )
        )

    W = 430
    GAP = 10
    HEADER = 310

    resized = []

    for label, img in panels:

        ratio = W / img.width
        height = int(img.height * ratio)

        img = img.resize(
            (W, height),
            Image.Resampling.LANCZOS
        )

        resized.append(
            (label, img)
        )

    max_height = max(
        img.height
        for _, img in resized
    )

    canvas_width = (
        len(resized) * W
        + (len(resized) - 1) * GAP
    )

    canvas = Image.new(
        "RGB",
        (
            canvas_width,
            max_height + HEADER
        ),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    # --------------------------------------------------
    # HEADER
    # --------------------------------------------------

    title = (
        f"FIXED ERROR #{rank}  |  SAMPLE {sample}\n"
        f"\n"
        f"ERROR DETECTED\n"
        f"Actual Breed       : {actual}\n"
        f"Wrong Prediction   : {before}\n"
        f"Confidence         : {confidence_before:.2%}\n"
        f"Error Category     : {category}\n"
        f"\n"
        f"INTERVENTION\n"
        f"{intervention}\n"
        f"\n"
        f"AFTER MITIGATION\n"
        f"Prediction         : {after}\n"
        f"Confidence         : {confidence_after:.2%}\n"
        f"STATUS             : HANDLED"
    )

    draw.multiline_text(
        (15, 12),
        title,
        fill="black",
        spacing=5
    )

    # --------------------------------------------------
    # PANELS
    # --------------------------------------------------

    for n, (label, img) in enumerate(resized):

        x = n * (W + GAP)

        canvas.paste(
            img,
            (x, HEADER)
        )

        draw.text(
            (x + 10, HEADER + 10),
            label,
            fill="white"
        )

    # --------------------------------------------------
    # SAVE
    # --------------------------------------------------

    filename = os.path.join(
        OUT_DIR,
        f"fixed_case_{rank}_sample_{sample:03d}.png"
    )

    canvas.save(
        filename,
        dpi=(150, 150)
    )

    created += 1

    fixed_rows.append({
        "sample_index": int(sample),
        "actual_class": actual,
        "error_prediction": before,
        "error_category": category,
        "confidence_before":
            confidence_before,
        "intervention": intervention,
        "after_prediction": after,
        "confidence_after":
            confidence_after,
        "status": "HANDLED"
    })

    print(
        f"[SAVED] {filename}"
    )

# --------------------------------------------------
# SAVE CSV
# --------------------------------------------------

fixed_csv = os.path.join(
    OUT_DIR,
    "fixed_cases_detailed.csv"
)

pd.DataFrame(
    fixed_rows
).to_csv(
    fixed_csv,
    index=False
)

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print()
print("=" * 70)
print("FIXED-ERROR PROOF COMPLETED")
print("=" * 70)

print(f"Fixed errors : {len(fixed)}")
print(f"Images       : {created}")
print(f"Output       : {OUT_DIR}")
print(f"CSV          : {fixed_csv}")

print()
print("Each image contains:")
print("  Original test image")
print("  Error detected")
print("  Actual breed")
print("  Wrong prediction")
print("  Confidence")
print("  Error category")
print("  Intervention")
print("  Grad-CAM evidence")
print("  SHAP evidence")
print("  Correct after prediction")
print("  HANDLED status")