import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from dog_breed_data_loader import load_data, CLASS_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "dog_breed_cnn.h5")
OUT = os.path.join(ROOT, "results", "case_44_comparison.png")

_, _, _, _, x_test, y_test = load_data()
model = tf.keras.models.load_model(MODEL)

# Case 44 prediction
idx = 44
prob = model.predict(x_test[idx:idx+1], verbose=0)[0]
pred = np.argmax(prob)

actual_name = CLASS_NAMES[y_test[idx]]
pred_name = CLASS_NAMES[pred]

# Find a reference image from predicted class
ref = np.where(y_test == pred)[0]

if len(ref) == 0:
    raise ValueError("No reference image found for predicted class.")

ref_idx = ref[0]

# Comparison
fig, ax = plt.subplots(1, 2, figsize=(12, 6))

ax[0].imshow(x_test[idx])
ax[0].axis("off")
ax[0].set_title(
    f"ACTUAL IMAGE\n"
    f"{actual_name.replace('_', ' ')}",
    fontsize=14
)

ax[1].imshow(x_test[ref_idx])
ax[1].axis("off")
ax[1].set_title(
    f"PREDICTED CLASS REFERENCE\n"
    f"{pred_name.replace('_', ' ')}\n"
    f"Confidence: {prob[pred]*100:.2f}%",
    fontsize=14
)

plt.suptitle(
    "CASE 44 — MODEL FAILURE COMPARISON",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig(OUT, dpi=200, bbox_inches="tight")
plt.close()

print("\n========== CASE 44 ==========")
print("Actual:", actual_name.replace("_", " "))
print("Predicted:", pred_name.replace("_", " "))
print(f"Confidence: {prob[pred]*100:.2f}%")
print("Reference image:", ref_idx)
print("Saved:", OUT)
