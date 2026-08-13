import os
import sys
import numpy as np
import tensorflow as tf

# Allow imports from src/
SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from shap_explainer import SHAPExplainer


CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def main():

    print("[INFO] Loading test data...")

    project_root = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    processed_dir = os.path.join(
        project_root,
        "data",
        "processed"
    )

    model_path = os.path.join(
        project_root,
        "models",
        "baseline_cnn.h5"
    )

    output_dir = os.path.join(
        project_root,
        "results",
        "figures",
        "shap"
    )

    x_test = np.load(
        os.path.join(processed_dir, "x_test.npy")
    )

    y_test = np.load(
        os.path.join(processed_dir, "y_test.npy")
    )

    print(f"[INFO] Test samples: {len(x_test)}")

    print("[INFO] Loading trained model...")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    model = tf.keras.models.load_model(model_path)

    # Build/call model before SHAP
    _ = model(
        tf.convert_to_tensor(
            x_test[:1],
            dtype=tf.float32
        ),
        training=False
    )

    print("[INFO] Generating predictions...")

    predictions = model.predict(
        x_test,
        batch_size=32,
        verbose=1
    )

    y_pred = np.argmax(
        predictions,
        axis=1
    )

    print(
        f"[INFO] Predictions generated: "
        f"{len(y_pred)}"
    )

    print("[INFO] Initializing SHAP...")

    explainer = SHAPExplainer(
        model=model,
        class_names=CLASS_NAMES,
        output_dir=output_dir
    )

    print("[INFO] Generating SHAP explanations...")

    explainer.explain(
        x_test=x_test,
        y_pred=y_pred,
        n_samples=20,
        n_background=50
    )

    print()
    print("=" * 60)
    print("[SUCCESS] SHAP analysis completed.")
    print("=" * 60)
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()