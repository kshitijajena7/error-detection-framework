import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from dog_breed_data_loader import load_data, CLASS_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "dog_breed_cnn.h5")
OUT = os.path.join(ROOT, "results", "dog_failure_comparison")
os.makedirs(OUT, exist_ok=True)

# Load test data and model
_, _, _, _, x_test, y_test = load_data()
model = tf.keras.models.load_model(MODEL)

# Predictions
probs = model.predict(x_test, verbose=0)
preds = np.argmax(probs, axis=1)
conf = np.max(probs, axis=1)

failures = np.where(preds != y_test)[0]

print(f"\nTest images: {len(y_test)}")
print(f"Failures: {len(failures)}")

# 12 failures per page
for page, start in enumerate(range(0, len(failures), 12), 1):

    selected = failures[start:start + 12]

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.ravel()

    for ax, i in zip(axes, selected):

        ax.imshow(x_test[i])
        ax.axis("off")

        actual = CLASS_NAMES[y_test[i]].replace("_", " ")
        predicted = CLASS_NAMES[preds[i]].replace("_", " ")
        confidence = conf[i] * 100

        ax.set_title(
            f"Test Index: {i}\n"
            f"ACTUAL: {actual}\n"
            f"PREDICTED: {predicted}\n"
            f"CONFIDENCE: {confidence:.2f}%\n"
            f"❌ WRONG",
            fontsize=10
        )

    for ax in axes[len(selected):]:
        ax.axis("off")

    plt.suptitle(
        f"DOG BREED CNN — FAILURE COMPARISON "
        f"{start + 1}-{start + len(selected)}",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout()

    filename = os.path.join(
        OUT,
        f"failure_comparison_{page}.png"
    )

    plt.savefig(filename, dpi=180, bbox_inches="tight")
    plt.close()

    print("Saved:", filename)

print("\n========== COMPLETE ==========")
print(f"Total failures displayed: {len(failures)}")
print(f"Gallery folder: {OUT}")