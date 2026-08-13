import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from failure_detector import FailureDetectorCallback

np.random.seed(42)
tf.random.set_seed(42)

PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_DIR    = os.path.join(PROJECT_ROOT, "models")


def configure_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("[INFO] No GPU found — running on CPU.")
        return
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            print(f"[INFO] GPU memory growth enabled: {gpu.name}")
        except RuntimeError as e:
            print(f"[WARN] {e}")

configure_gpu()


def build_cnn_model(input_shape=(32, 32, 3), num_classes=10):
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # Block 1 — 32 filters
        layers.Conv2D(32, (3,3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3,3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.2),

        # Block 2 — 64 filters
        layers.Conv2D(64, (3,3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3,3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.3),

        # Block 3 — 128 filters
        layers.Conv2D(128, (3,3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3,3), padding="same", activation="relu",
                      name="last_conv_layer"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(0.4),

        # Classification head
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ])

    # model.compile(
    #     optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
    #     loss="sparse_categorical_crossentropy",
    #     metrics=["accuracy"],
    #     run_eagerly=True,   # ensures .numpy() works in all callbacks
    # )
    # return model



    model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-3,
        clipnorm=1.0
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
    run_eagerly=True,
)

    # model.make_train_function()

    # return model


# def compile_model(model):
#     """
#     Recompile a model (e.g. loaded from .h5) with run_eagerly=True.
#     When a model is loaded from disk its saved compile settings are restored
#     WITHOUT run_eagerly=True. Training will crash if any callback calls
#     .numpy() without this. Always call this after load_trained_model().
#     """
#     model.compile(
#         optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0),
#         loss="sparse_categorical_crossentropy",
#         metrics=["accuracy"],
#         run_eagerly=True,   # THE FIX — must be here, before model.fit()
#     )
#     print("[INFO] Model compiled with run_eagerly=True.")
#     return model


def compile_model(model):
    """
    Recompile a loaded model for training.
    """

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-3,
            clipnorm=1.0
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
        run_eagerly=True,
    )

    print("[INFO] Model compiled with run_eagerly=True.")

    return model


def get_callbacks(checkpoint_path):
    return [
        callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


def load_processed_data():
    files = ["x_train","y_train","x_val","y_val","x_test","y_test"]
    missing = [f for f in files
               if not os.path.exists(os.path.join(PROCESSED_DIR, f"{f}.npy"))]
    if missing:
        raise FileNotFoundError(
            f"Missing: {missing}. Run `python src/data_loader.py` first.")
    return tuple(np.load(os.path.join(PROCESSED_DIR, f"{f}.npy")) for f in files)


def train_model(model, x_tr, y_tr, x_val, y_val,
                epochs=40, batch_size=32, checkpoint_path=None,
                extra_callbacks=None, class_names=None):
    if checkpoint_path is None:
        os.makedirs(MODELS_DIR, exist_ok=True)
        checkpoint_path = os.path.join(MODELS_DIR, "baseline_cnn.h5")

    all_callbacks = get_callbacks(checkpoint_path)
    if extra_callbacks:
        all_callbacks = all_callbacks + list(extra_callbacks)

    history = model.fit(
        x_tr, y_tr,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=all_callbacks,
        verbose=1,
    )

    best = max(history.history["val_accuracy"])
    ep   = int(np.argmax(history.history["val_accuracy"])) + 1
    print(f"\nBest val accuracy : {best:.4f}  at epoch {ep}")
    print(f"Checkpoint saved  : {os.path.relpath(checkpoint_path, PROJECT_ROOT)}")
    return history


def load_trained_model(checkpoint_path=None):
    if checkpoint_path is None:
        checkpoint_path = os.path.join(MODELS_DIR, "baseline_cnn.h5")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"No checkpoint at {checkpoint_path}.")
    return tf.keras.models.load_model(checkpoint_path)


def run_module_2(force_retrain=False):
    x_tr, y_tr, x_val, y_val, x_test, y_test = load_processed_data()

    CLASS_NAMES = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    ]

    checkpoint_path = os.path.join(MODELS_DIR, "baseline_cnn.h5")

    if os.path.exists(checkpoint_path) and not force_retrain:
        print("\n[INFO] Loading existing trained model...")
        model = load_trained_model(checkpoint_path)
        # ── FIX: recompile BEFORE model.fit() is called ──────────────────────
        # Loaded .h5 models do NOT have run_eagerly=True.
        # Without this, the failure detector callback crashes with:
        #   TypeError: 'NoneType' object is not callable
        # Recompiling here (before fit) ensures train_function is built
        # correctly in eager mode from the start.
        compile_model(model)
        # ─────────────────────────────────────────────────────────────────────
        print("[INFO] Model ready. Skipping initial training.\n")
    else:
        print("\n[INFO] No trained model found. Starting training...\n")
        model = build_cnn_model(input_shape=x_tr.shape[1:])

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy (quick check): {acc:.4f}")

    model.summary()

    # failure_callback = FailureDetectorCallback(
    #     x_probe=x_val,
    #     y_probe=y_val,
    #     class_names=CLASS_NAMES,
    #     project_root=PROJECT_ROOT,
    #     batch_size=32,
    # )

    # train_model(
    #     model, x_tr, y_tr, x_val, y_val,
    #     extra_callbacks=[failure_callback],
    # )






    if force_retrain:
       print("\n[INFO] Training requested. Starting training...\n")

       failure_callback = FailureDetectorCallback(
        x_probe=x_val,
        y_probe=y_val,
        class_names=CLASS_NAMES,
        project_root=PROJECT_ROOT,
        batch_size=32,
      )

       train_model(
        model,
        x_tr,
        y_tr,
        x_val,
        y_val,
        extra_callbacks=[failure_callback],
    )

    else:
        print("\n[INFO] Existing model loaded.")
        print("[INFO] Training skipped.")
        print("[INFO] Ready for failure analysis.")


if __name__ == "__main__":
    run_module_2(force_retrain=False)