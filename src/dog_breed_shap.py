import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA = os.path.join(ROOT, "data", "dog_breed_processed")
MODEL = os.path.join(ROOT, "models", "dog_breed_cnn.h5")
PRED = os.path.join(ROOT, "results", "dog_breed", "predictions_full.csv")
OUTPUT_DIR = os.path.join( PROJECT_ROOT, "results", "dog_breed_shap")
RES = os.path.join(ROOT, "results", "dog_breed")

CLASSES = [
    "Alaskan_Malamute",
    "Doberman",
    "German_Shepherd",
    "Golden_Retriever",
    "Labrador_Retriever",
    "Siberian_Husky"
]


def name(i):
    return CLASSES[int(i)]


def main():

    print("\n" + "=" * 65)
    print("DOG BREED SHAP EXPLAINABILITY")
    print("=" * 65)

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(RES, exist_ok=True)

    # ------------------------------------------------------------
    # DATA
    # ------------------------------------------------------------

    x = np.load(os.path.join(DATA, "x_test.npy")).astype("float32")
    y = np.load(os.path.join(DATA, "y_test.npy")).flatten()

    print(f"[INFO] SHAP version: {shap.__version__}")
    print(f"[INFO] Test samples: {len(x)}")
    print(f"[INFO] Image shape: {x.shape[1:]}")
    print(f"[INFO] Classes: {CLASSES}")

    # ------------------------------------------------------------
    # MODEL
    # ------------------------------------------------------------

    model = tf.keras.models.load_model(
        MODEL,
        compile=False
    )

    model(np.zeros((1, 128, 128, 3), dtype="float32"))

    print("[INFO] Model loaded.")
    print(f"[INFO] Model output shape: {model.output_shape}")

    # ------------------------------------------------------------
    # PREDICTIONS
    # ------------------------------------------------------------

    df = pd.read_csv(PRED)
    failures = df[df["correct"] == False].copy()

    print(f"[INFO] Prediction rows: {len(df)}")
    print(f"[INFO] Current failures: {len(failures)}")

    probs = model.predict(
        x,
        batch_size=32,
        verbose=1
    )

    pred = np.argmax(probs, axis=1)

    print(f"[INFO] Failures from model: {np.sum(y != pred)}")

    # ------------------------------------------------------------
    # SHAP
    # ------------------------------------------------------------

    GRID = 8
    N_FEATURES = GRID * GRID

    def make_image(mask, original):

        img = original.copy()
        base = original.mean(axis=(0, 1))

        h, w = original.shape[:2]
        rh, rw = h // GRID, w // GRID

        for i in range(N_FEATURES):

            if mask[i] < 0.5:

                r = i // GRID
                c = i % GRID

                y1 = r * rh
                y2 = h if r == GRID - 1 else (r + 1) * rh
                x1 = c * rw
                x2 = w if c == GRID - 1 else (c + 1) * rw

                img[y1:y2, x1:x2] = base

        return img

    results = []

    print("\n" + "=" * 65)
    print(f"GENERATING SHAP FOR {len(failures)} FAILURES")
    print("=" * 65)

    for n, (_, row) in enumerate(
        failures.iterrows(),
        start=1
    ):

        idx = int(row["sample_index"])
        actual = int(y[idx])
        predicted = int(pred[idx])
        confidence = float(probs[idx, predicted])

        print(
            f"\n[{n}/{len(failures)}] "
            f"Sample {idx}: "
            f"{name(actual)} -> {name(predicted)} "
            f"({confidence:.2%})"
        )

        original = x[idx]

        def predict_fn(z):

            images = np.array([
                make_image(v, original)
                for v in z
            ])

            return model.predict(
                images,
                verbose=0
            )[:, predicted]

        background = np.ones(
            (1, N_FEATURES),
            dtype="float32"
        )

        sample = np.ones(
            (1, N_FEATURES),
            dtype="float32"
        )

        explainer = shap.KernelExplainer(
            predict_fn,
            background
        )

        sv = explainer.shap_values(
            sample,
            nsamples=100,
            l1_reg="num_features(20)"
        )

        if isinstance(sv, list):
            sv = sv[0]

        sv = np.asarray(sv).reshape(-1)

        # --------------------------------------------------------
        # Convert 64 SHAP regions to image
        # --------------------------------------------------------

        h, w = original.shape[:2]
        rh, rw = h // GRID, w // GRID

        heat = np.zeros((h, w))

        for i, value in enumerate(sv):

            r = i // GRID
            c = i % GRID

            y1 = r * rh
            y2 = h if r == GRID - 1 else (r + 1) * rh
            x1 = c * rw
            x2 = w if c == GRID - 1 else (c + 1) * rw

            heat[y1:y2, x1:x2] = value

        # --------------------------------------------------------
        # SAVE FIGURE
        # --------------------------------------------------------

        vmax = np.max(np.abs(heat)) + 1e-8

        fig, ax = plt.subplots(
            1, 3,
            figsize=(12, 4)
        )

        ax[0].imshow(original)
        ax[0].set_title(
            f"Original\nActual: {name(actual)}"
        )
        ax[0].axis("off")

        im = ax[1].imshow(
            heat,
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax
        )
        ax[1].set_title(
            f"SHAP\nPredicted: {name(predicted)}"
        )
        ax[1].axis("off")
        plt.colorbar(im, ax=ax[1])

        normalized = (
            heat - heat.min()
        ) / (
            heat.max() - heat.min() + 1e-8
        )

        cmap = plt.get_cmap("RdBu_r")
        overlay = (
            original * 0.6
            + cmap(normalized)[..., :3] * 0.4
        )

        ax[2].imshow(
            np.clip(overlay, 0, 1)
        )
        ax[2].set_title("SHAP Overlay")
        ax[2].axis("off")

        fig.suptitle(
            f"SHAP Failure | Sample {idx} | "
            f"{name(actual)} → {name(predicted)} | "
            f"{confidence:.2%}"
        )

        plt.tight_layout()

        outfile = os.path.join(
            OUT,
            f"failure_{n:02d}_sample_{idx:03d}.png"
        )

        plt.savefig(
            outfile,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close()

        results.append({
            "failure_number": n,
            "sample_index": idx,
            "actual_class": name(actual),
            "predicted_class": name(predicted),
            "confidence": confidence,
            "shap_min": float(heat.min()),
            "shap_max": float(heat.max()),
            "shap_mean": float(heat.mean()),
            "shap_abs_mean": float(np.abs(heat).mean()),
            "figure": outfile
        })

        print(f"[SAVED] {outfile}")

    # ------------------------------------------------------------
    # SAVE RESULTS
    # ------------------------------------------------------------

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        os.path.join(
            RES,
            "dog_breed_shap_summary.csv"
        ),
        index=False
    )

    with open(
        os.path.join(
            RES,
            "dog_breed_shap_summary.json"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            {
                "dataset": "Dog Breed",
                "test_samples": len(x),
                "failures": len(failures),
                "explained": len(results),
                "shap_regions": N_FEATURES
            },
            f,
            indent=2
        )

    print("\n" + "=" * 65)
    print("DOG BREED SHAP COMPLETED")
    print("=" * 65)
    print(f"Test samples : {len(x)}")
    print(f"Failures     : {len(failures)}")
    print(f"SHAP created : {len(results)}")
    print(f"Output       : {OUT}")


if __name__ == "__main__":
    main()