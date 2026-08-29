import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from dog_breed_data_loader import load_data, CLASS_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "dog_breed_cnn.h5")
OUT = os.path.join(ROOT, "results", "dog_failure_gallery")

os.makedirs(OUT, exist_ok=True)

# Load test data
_, _, _, _, x_test, y_test = load_data()

# Load trained CNN
model = tf.keras.models.load_model(MODEL)

# Predictions
probs = model.predict(x_test, verbose=0)
preds = np.argmax(probs, axis=1)
conf = np.max(probs, axis=1)

failures = np.where(preds != y_test)[0]

print(f"\nTotal test images: {len(y_test)}")
print(f"Total failures: {len(failures)}")

# Create galleries: 20 images per page
for page, start in enumerate(range(0, len(failures), 20), 1):

    selected = failures[start:start + 20]

    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    axes = axes.ravel()

    for ax, i in zip(axes, selected):
        ax.imshow(x_test[i])
        ax.axis("off")

        actual = CLASS_NAMES[y_test[i]]
        predicted = CLASS_NAMES[preds[i]]
        confidence = conf[i] * 100

        ax.set_title(
            f"Index: {i}\n"
            f"Actual: {actual}\n"
            f"Pred: {predicted}\n"
            f"Confidence: {confidence:.1f}%",
            fontsize=8
        )

    # Hide unused boxes
    for ax in axes[len(selected):]:
        ax.axis("off")

    plt.suptitle(
        f"CNN Failure Gallery {page} "
        f"(Failures {start + 1}-{start + len(selected)})",
        fontsize=16
    )

    plt.tight_layout()

    file = os.path.join(
        OUT,
        f"failure_gallery_{page}.png"
    )

    plt.savefig(file, dpi=150, bbox_inches="tight")
    plt.close()

    print("Saved:", file)

print("\nFailure gallery completed.")