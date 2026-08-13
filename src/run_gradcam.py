import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import CLASS_NAMES, PROJECT_ROOT
from model import load_trained_model, load_processed_data
from evaluate import get_predictions
from gradcam import GradCAM


def main():
    print("\n[INFO] Loading test data...")
    _, _, _, _, x_test, y_test = load_processed_data()

    print("[INFO] Loading trained model...")
    model = load_trained_model()

    print("[INFO] Generating predictions...")
    probs, y_pred = get_predictions(model, x_test)

    output_dir = os.path.join(
        PROJECT_ROOT, "results", "figures", "gradcam"
    )
    os.makedirs(output_dir, exist_ok=True)

    print("[INFO] Initializing Grad-CAM...")

    gradcam = GradCAM(
        model=model,
        last_conv_layer_name="last_conv_layer",
        class_names=CLASS_NAMES,
        output_dir=output_dir,
    )

    print("[INFO] Generating Grad-CAM heatmaps...")

    gradcam.generate_for_dataset(
        x_test=x_test,
        y_true=y_test,
        y_pred=y_pred,
        probs=probs,
        n_correct=5,
        n_incorrect=10,
    )

    print("\n" + "=" * 60)
    print("Grad-CAM analysis completed successfully.")
    print("=" * 60)
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()