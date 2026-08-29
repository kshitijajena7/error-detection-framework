import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "dog_breed_processed")
MODEL = os.path.join(ROOT, "models", "dog_breed_cnn.h5")
OUT = os.path.join(ROOT, "results", "dog_breed_gradcam")

os.makedirs(OUT, exist_ok=True)


# ---------- LOAD DATA ----------
x = np.load(os.path.join(DATA, "x_test.npy"))
y = np.load(os.path.join(DATA, "y_test.npy"))
classes = np.load(
    os.path.join(DATA, "class_names.npy"),
    allow_pickle=True
).tolist()

model = load_model(MODEL, compile=False)

print("=" * 60)
print("DOG BREED GRAD-CAM")
print("=" * 60)

print("Test images:", len(x))
print("Classes:", classes)


# ---------- PREDICTIONS ----------
predictions = model.predict(x, verbose=0)
pred = np.argmax(predictions, axis=1)
confidence = np.max(predictions, axis=1)

failures = np.where(pred != y)[0]

print("Failures:", len(failures))


# ---------- LAST CONV LAYER ----------
conv_layer = [
    layer for layer in model.layers
    if isinstance(layer, tf.keras.layers.Conv2D)
][-1]

print("Grad-CAM layer:", conv_layer.name)


# ---------- GRAD-CAM ----------
def gradcam(image, class_index):

    image = tf.convert_to_tensor(
        image[None, ...],
        dtype=tf.float32
    )

    conv_index = model.layers.index(conv_layer)

    with tf.GradientTape() as tape:

        x = image
        conv_output = None

        for i, layer in enumerate(model.layers):

            x = layer(x, training=False)

            if i == conv_index:
                conv_output = x

        predictions = x

        score = predictions[:, class_index]

    gradients = tape.gradient(
        score,
        conv_output
    )

    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    cam = tf.reduce_sum(
        conv_output * weights[:, None, None, :],
        axis=-1
    )[0]

    cam = tf.maximum(cam, 0)

    cam /= tf.reduce_max(cam) + 1e-8

    cam = tf.image.resize(
        cam[..., None],
        (128, 128)
    )

    return cam.numpy().squeeze()


# ---------- GENERATE ALL ----------
summary = []

for number, idx in enumerate(failures, 1):

    actual = classes[y[idx]]
    predicted = classes[pred[idx]]
    conf = confidence[idx] * 100

    print(
        f"[{number}/{len(failures)}] "
        f"Test {idx}: "
        f"{actual} -> {predicted} "
        f"({conf:.2f}%)"
    )

    heatmap = gradcam(
        x[idx],
        pred[idx]
    )

    fig, ax = plt.subplots(
        1, 3,
        figsize=(13, 4)
    )

    # Original
    ax[0].imshow(x[idx])
    ax[0].set_title(
        f"ACTUAL\n{actual.replace('_', ' ')}"
    )
    ax[0].axis("off")

    # Heatmap
    ax[1].imshow(
        heatmap,
        cmap="jet"
    )
    ax[1].set_title("GRAD-CAM")
    ax[1].axis("off")

    # Overlay
    ax[2].imshow(x[idx])
    ax[2].imshow(
        heatmap,
        cmap="jet",
        alpha=0.45
    )
    ax[2].set_title(
        f"PREDICTED\n"
        f"{predicted.replace('_', ' ')}\n"
        f"Confidence: {conf:.2f}%"
    )
    ax[2].axis("off")

    fig.suptitle(
        f"Failure Case {number} | Test Index {idx}",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout()

    filename = os.path.join(
        OUT,
        f"failure_{number:02d}_test_{idx:03d}.png"
    )

    plt.savefig(
        filename,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()

    summary.append({
        "case": number,
        "test_index": int(idx),
        "actual": actual,
        "predicted": predicted,
        "confidence": round(float(conf), 2),
        "image": filename
    })


# ---------- SAVE SUMMARY ----------
pd.DataFrame(summary).to_csv(
    os.path.join(
        OUT,
        "gradcam_summary.csv"
    ),
    index=False
)

with open(
    os.path.join(
        OUT,
        "gradcam_summary.json"
    ),
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        summary,
        f,
        indent=2
    )


print("\n" + "=" * 60)
print("GRAD-CAM COMPLETED")
print("=" * 60)
print("Total test images:", len(x))
print("Total failures:", len(failures))
print("Grad-CAM images:", len(summary))
print("Saved in:", OUT)