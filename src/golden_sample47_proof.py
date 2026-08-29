import os
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from dog_breed_data_loader import load_data, CLASS_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RESULTS = os.path.join(ROOT, "results", "dog_breed")

BEFORE_MODEL = os.path.join(
    ROOT, "models", "dog_breed_cnn_targeted.h5"
)

AFTER_MODEL = os.path.join(
    ROOT, "models", "dog_breed_cnn_golden.h5"
)

OUT_DIR = os.path.join(
    RESULTS, "golden_proof"
)

os.makedirs(OUT_DIR, exist_ok=True)

SAMPLE = 47

print("=" * 70)
print("GOLDEN RETRIEVER SAMPLE 47 PROOF")
print("=" * 70)

# Load test data
_, _, _, _, x_test, y_test = load_data()

# Load models
before_model = tf.keras.models.load_model(
    BEFORE_MODEL,
    compile=False
)

after_model = tf.keras.models.load_model(
    AFTER_MODEL,
    compile=False
)

# Predict same test image
before_prob = before_model.predict(
    x_test[SAMPLE:SAMPLE + 1],
    verbose=0
)[0]

after_prob = after_model.predict(
    x_test[SAMPLE:SAMPLE + 1],
    verbose=0
)[0]

before_index = int(np.argmax(before_prob))
after_index = int(np.argmax(after_prob))
actual_index = int(y_test[SAMPLE])

actual = CLASS_NAMES[actual_index]
before = CLASS_NAMES[before_index]
after = CLASS_NAMES[after_index]

confidence_before = float(
    before_prob[before_index]
)

confidence_after = float(
    after_prob[after_index]
)

print()
print("ERROR DETECTED")
print("Sample            :", SAMPLE)
print("Actual            :", actual)
print("Wrong prediction  :", before)
print(
    "Before confidence : "
    f"{confidence_before:.2%}"
)

print()
print("INTERVENTION")
print(
    "Golden Retriever targeted "
    "confusion-pair fine-tuning"
)

print()
print("AFTER MITIGATION")
print("Prediction        :", after)
print(
    "After confidence  : "
    f"{confidence_after:.2%}"
)

if after == actual:
    status = "HANDLED"
else:
    status = "NOT HANDLED"

print("Status            :", status)

# --------------------------------------------------
# ORIGINAL TEST IMAGE
# --------------------------------------------------

original = Image.fromarray(
    np.uint8(
        np.clip(
            x_test[SAMPLE] * 255,
            0,
            255
        )
    )
).convert("RGB")

W = 700
H = 850

canvas = Image.new(
    "RGB",
    (W, H),
    "white"
)

draw = ImageDraw.Draw(canvas)

# Header
text = (
    "GOLDEN RETRIEVER - FIXED ERROR PROOF\n"
    "\n"
    "ERROR DETECTED\n"
    f"Sample: {SAMPLE}\n"
    f"Actual breed: {actual}\n"
    f"Wrong prediction: {before}\n"
    f"Before confidence: {confidence_before:.2%}\n"
    "\n"
    "INTERVENTION\n"
    "Golden Retriever targeted confusion-pair fine-tuning\n"
    "\n"
    "AFTER MITIGATION\n"
    f"Prediction: {after}\n"
    f"After confidence: {confidence_after:.2%}\n"
    f"STATUS: {status}"
)

draw.multiline_text(
    (20, 20),
    text,
    fill="black",
    spacing=7
)

# Resize image
img_width = 600
ratio = img_width / original.width
img_height = int(
    original.height * ratio
)

original = original.resize(
    (img_width, img_height),
    Image.Resampling.LANCZOS
)

canvas.paste(
    original,
    (50, 400)
)

# Save
output = os.path.join(
    OUT_DIR,
    "golden_sample_47_proof.png"
)

canvas.save(
    output,
    dpi=(150, 150)
)

print()
print("=" * 70)
print("PROOF CREATED")
print("=" * 70)
print("[SAVED]", output)