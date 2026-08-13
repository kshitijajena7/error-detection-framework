"""
gradcam.py
Grad-CAM implementation for the CIFAR-10 CNN model.

This module does NOT modify or retrain the model.
It only generates Grad-CAM visualizations from an existing trained model.
"""

import os
import numpy as np
import tensorflow as tf

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from typing import List


class GradCAM:

    def __init__(
        self,
        model: tf.keras.Model,
        last_conv_layer_name: str,
        class_names: List,
        output_dir: str
    ):

        self.model = model
        self.last_conv_layer_name = last_conv_layer_name
        self.class_names = class_names
        self.output_dir = output_dir

        os.makedirs(self.output_dir, exist_ok=True)

        # Make sure the loaded model is built.
        dummy = tf.zeros((1, 32, 32, 3), dtype=tf.float32)
        _ = self.model(dummy, training=False)

        # Check that the requested layer exists.
        try:
            self.target_layer = self.model.get_layer(
                self.last_conv_layer_name
            )
        except ValueError:
            available = [layer.name for layer in self.model.layers]

            raise ValueError(
                f"Layer '{self.last_conv_layer_name}' not found.\n"
                f"Available layers:\n{available}"
            )

        print(
            f"[INFO] Grad-CAM initialized using layer: "
            f"{self.last_conv_layer_name}"
        )

    # ---------------------------------------------------------
    # Grad-CAM heatmap
    # ---------------------------------------------------------

    def heatmap(
        self,
        img: np.ndarray,
        pred_class_idx: int = None
    ):

        # Convert image to TensorFlow tensor.
        img_in = tf.convert_to_tensor(
            img[np.newaxis, ...],
            dtype=tf.float32
        )

        with tf.GradientTape() as tape:

            # Watch the input tensor.
            tape.watch(img_in)

            x = img_in
            conv_outputs = None

            # IMPORTANT:
            # Run through the actual loaded model layer-by-layer.
            # This keeps the convolutional activation connected
            # to the final prediction for GradientTape.
            for layer in self.model.layers:

                x = layer(x, training=False)

                if layer.name == self.last_conv_layer_name:
                    conv_outputs = x

            predictions = x

            if conv_outputs is None:
                raise RuntimeError(
                    f"Could not capture layer "
                    f"'{self.last_conv_layer_name}'."
                )

            # Select predicted class if not supplied.
            if pred_class_idx is None:
                pred_class_idx = int(
                    tf.argmax(predictions[0])
                )

            class_score = predictions[:, pred_class_idx]

        # Calculate gradient of selected class score
        # with respect to convolutional activations.
        grads = tape.gradient(
            class_score,
            conv_outputs
        )

        if grads is None:
            raise RuntimeError(
                "Gradients are None.\n"
                "The selected convolutional layer is not "
                "connected to the model output."
            )

        # Global average pooling over spatial dimensions.
        pooled_grads = tf.reduce_mean(
            grads,
            axis=(1, 2)
        )

        # Remove batch dimension.
        conv_output = conv_outputs[0]
        pooled_grad = pooled_grads[0]

        # Weight each feature map by its gradient importance.
        cam = tf.reduce_sum(
            conv_output * pooled_grad,
            axis=-1
        )

        # ReLU.
        cam = tf.maximum(cam, 0)

        # Normalize between 0 and 1.
        max_value = tf.reduce_max(cam)

        cam = cam / (
            max_value + tf.keras.backend.epsilon()
        )

        # Resize to CIFAR-10 image size.
        cam = tf.image.resize(
            cam[..., tf.newaxis],
            (img.shape[0], img.shape[1])
        )

        cam = tf.squeeze(cam)

        confidence = float(
            predictions[0, pred_class_idx]
        )

        return (
            cam.numpy().astype("float32"),
            pred_class_idx,
            confidence
        )

    # ---------------------------------------------------------
    # Overlay heatmap on original image
    # ---------------------------------------------------------

    def overlay(
        self,
        img: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.4
    ):

        heatmap_color = plt.get_cmap("jet")(
            heatmap
        )[..., :3]

        heatmap_color = tf.image.resize(
            heatmap_color,
            (img.shape[0], img.shape[1])
        ).numpy()

        overlay = (
            heatmap_color * alpha
            + img * (1.0 - alpha)
        )

        return np.clip(
            overlay,
            0,
            1
        )

    # ---------------------------------------------------------
    # Class name helper
    # ---------------------------------------------------------

    def _cname(self, idx):

        idx = int(idx)

        if 0 <= idx < len(self.class_names):
            return self.class_names[idx]

        return str(idx)

    # ---------------------------------------------------------
    # Save one Grad-CAM example
    # ---------------------------------------------------------

    def _save_single(
        self,
        img,
        true_label,
        predicted_label,
        sample_index,
        tag
    ):

        heatmap, _, confidence = self.heatmap(
            img,
            pred_class_idx=predicted_label
        )

        overlay = self.overlay(
            img,
            heatmap
        )

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(9, 3)
        )

        # Original image
        axes[0].imshow(img)
        axes[0].set_title("Original")
        axes[0].axis("off")

        # Heatmap
        axes[1].imshow(
            heatmap,
            cmap="jet"
        )
        axes[1].set_title("Heatmap")
        axes[1].axis("off")

        # Overlay
        axes[2].imshow(overlay)
        axes[2].set_title("Grad-CAM Overlay")
        axes[2].axis("off")

        status = (
            "Correct"
            if true_label == predicted_label
            else "Wrong"
        )

        fig.suptitle(
            f"{status} | "
            f"True: {self._cname(true_label)} | "
            f"Pred: {self._cname(predicted_label)} | "
            f"Confidence: {confidence:.2%}",
            fontsize=9,
            fontweight="bold"
        )

        plt.tight_layout()

        filename = os.path.join(
            self.output_dir,
            f"gradcam_{tag}_idx{int(sample_index):05d}.png"
        )

        plt.savefig(
            filename,
            dpi=120,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved: {filename}")

    # ---------------------------------------------------------
    # Save grid
    # ---------------------------------------------------------

    def _save_grid(
        self,
        x_test,
        y_true,
        y_pred,
        indices,
        filename,
        title
    ):

        n = len(indices)

        if n == 0:
            return

        cols = min(n, 5)
        rows = int(np.ceil(n / cols)) * 2

        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=(cols * 2.5, rows * 2.5)
        )

        axes = np.asarray(axes).reshape(
            rows,
            cols
        )

        for i, sample_index in enumerate(indices):

            image_row = (i // cols) * 2
            column = i % cols

            img = x_test[sample_index]

            heatmap, _, confidence = self.heatmap(
                img,
                pred_class_idx=int(
                    y_pred[sample_index]
                )
            )

            overlay = self.overlay(
                img,
                heatmap
            )

            # Original
            axes[
                image_row,
                column
            ].imshow(img)

            axes[
                image_row,
                column
            ].axis("off")

            axes[
                image_row,
                column
            ].set_title(
                f"T: {self._cname(int(y_true[sample_index]))}\n"
                f"P: {self._cname(int(y_pred[sample_index]))}\n"
                f"{confidence:.0%}",
                fontsize=7
            )

            # Grad-CAM overlay
            axes[
                image_row + 1,
                column
            ].imshow(overlay)

            axes[
                image_row + 1,
                column
            ].axis("off")

            axes[
                image_row + 1,
                column
            ].set_title(
                "Grad-CAM",
                fontsize=7
            )

        # Hide unused axes.
        total_slots = rows * cols

        for i in range(len(indices), total_slots):

            r = i // cols
            c = i % cols

            axes[r, c].axis("off")

        fig.suptitle(
            title,
            fontsize=11,
            fontweight="bold"
        )

        plt.tight_layout()

        path = os.path.join(
            self.output_dir,
            filename
        )

        plt.savefig(
            path,
            dpi=120,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved grid: {path}")

    # ---------------------------------------------------------
    # Generate Grad-CAM for correct + incorrect samples
    # ---------------------------------------------------------

    def generate_for_dataset(
        self,
        x_test,
        y_true,
        y_pred,
        probs=None,
        n_correct=5,
        n_incorrect=10
    ):

        y_true = np.asarray(
            y_true
        ).flatten()

        y_pred = np.asarray(
            y_pred
        ).flatten()

        rng = np.random.default_rng(42)

        correct_indices = np.where(
            y_true == y_pred
        )[0]

        incorrect_indices = np.where(
            y_true != y_pred
        )[0]

        selected_correct = rng.choice(
            correct_indices,
            size=min(
                n_correct,
                len(correct_indices)
            ),
            replace=False
        )

        selected_incorrect = rng.choice(
            incorrect_indices,
            size=min(
                n_incorrect,
                len(incorrect_indices)
            ),
            replace=False
        )

        print(
            f"[INFO] Selected "
            f"{len(selected_correct)} correct and "
            f"{len(selected_incorrect)} incorrect samples."
        )

        # Correct examples
        for sample_index in selected_correct:

            self._save_single(
                x_test[sample_index],
                int(y_true[sample_index]),
                int(y_pred[sample_index]),
                int(sample_index),
                "correct"
            )

        # Incorrect examples
        for sample_index in selected_incorrect:

            self._save_single(
                x_test[sample_index],
                int(y_true[sample_index]),
                int(y_pred[sample_index]),
                int(sample_index),
                "incorrect"
            )

        # Correct grid
        self._save_grid(
            x_test,
            y_true,
            y_pred,
            selected_correct,
            "gradcam_grid_correct.png",
            "Correct Predictions - Grad-CAM"
        )

        # Incorrect grid
        self._save_grid(
            x_test,
            y_true,
            y_pred,
            selected_incorrect,
            "gradcam_grid_incorrect.png",
            "Incorrect Predictions - Grad-CAM"
        )

        print(
            f"\n[INFO] Grad-CAM completed: "
            f"{len(selected_correct)} correct + "
            f"{len(selected_incorrect)} incorrect"
        )