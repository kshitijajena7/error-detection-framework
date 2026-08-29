import os
import numpy as np
import pandas as pd
import tensorflow as tf

from dog_breed_data_loader import load_data, CLASS_NAMES


# ============================================================
# PATHS
# ============================================================

ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(
    ROOT,
    "models"
)

RESULT_DIR = os.path.join(
    ROOT,
    "results",
    "dog_breed"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

TRANSFER_MODEL = os.path.join(
    MODEL_DIR,
    "dog_breed_cnn_transfer.h5"
)

RESULT_CSV = os.path.join(
    RESULT_DIR,
    "transfer_learning_result.csv"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("DOG BREED TRANSFER LEARNING IMPROVEMENT")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

print("\n[INFO] Loading dog-breed dataset...")

(
    x_train,
    y_train,
    x_val,
    y_val,
    x_test,
    y_test
) = load_data()

print("\nDATASET")
print("-" * 50)

print("Train      :", x_train.shape)
print("Validation :", x_val.shape)
print("Test       :", x_test.shape)
print("Classes    :", CLASS_NAMES)


# ============================================================
# DATA AUGMENTATION
# ============================================================

augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip(
            "horizontal"
        ),

        tf.keras.layers.RandomRotation(
            0.08
        ),

        tf.keras.layers.RandomZoom(
            0.10
        ),

        tf.keras.layers.RandomContrast(
            0.10
        ),

        tf.keras.layers.RandomTranslation(
            0.05,
            0.05
        ),
    ],
    name="dog_breed_augmentation"
)


# ============================================================
# PRETRAINED MOBILENETV2
# ============================================================

print("\n[INFO] Loading MobileNetV2 pretrained on ImageNet...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights="imagenet"
)

# Stage 1:
# Keep pretrained feature extractor frozen.

base_model.trainable = False


# ============================================================
# BUILD MODEL
# ============================================================

inputs = tf.keras.Input(
    shape=(128, 128, 3)
)

x = augmentation(inputs)

# Current loader produces pixels in [0, 1].
# MobileNetV2 expects approximately [-1, 1].

x = tf.keras.layers.Rescaling(
    scale=2.0,
    offset=-1.0
)(x)

x = base_model(
    x,
    training=False
)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.BatchNormalization()(x)

x = tf.keras.layers.Dense(
    128,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(
    0.35
)(x)

outputs = tf.keras.layers.Dense(
    len(CLASS_NAMES),
    activation="softmax"
)(x)

model = tf.keras.Model(
    inputs,
    outputs
)


# ============================================================
# STAGE 1 - TRAIN CLASSIFICATION HEAD
# ============================================================

print("\n" + "=" * 70)
print("STAGE 1 - TRAINING CLASSIFICATION HEAD")
print("=" * 70)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-3
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks_stage1 = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=5,
        restore_best_weights=True
    )
]

history1 = model.fit(
    x_train,
    y_train,
    validation_data=(
        x_val,
        y_val
    ),
    epochs=15,
    batch_size=16,
    callbacks=callbacks_stage1,
    verbose=1
)


# ============================================================
# STAGE 2 - FINE-TUNE LAST 30 LAYERS
# ============================================================

print("\n" + "=" * 70)
print("STAGE 2 - FINE-TUNING LAST MOBILENETV2 LAYERS")
print("=" * 70)

base_model.trainable = True

# Freeze all but the last 30 layers.

for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep BatchNormalization layers frozen.
# This is useful with a small dataset.

for layer in base_model.layers:
    if isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = False


model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks_stage2 = [
    tf.keras.callbacks.ModelCheckpoint(
        TRANSFER_MODEL,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=6,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        patience=2,
        factor=0.3,
        min_lr=1e-7,
        verbose=1
    )
]

history2 = model.fit(
    x_train,
    y_train,
    validation_data=(
        x_val,
        y_val
    ),
    epochs=20,
    batch_size=16,
    callbacks=callbacks_stage2,
    verbose=1
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(
    TRANSFER_MODEL
)

print(
    "\n[SAVED MODEL]",
    TRANSFER_MODEL
)


# ============================================================
# EVALUATE TRANSFER MODEL
# ============================================================

print("\n" + "=" * 70)
print("TRANSFER MODEL EVALUATION")
print("=" * 70)

transfer_loss, transfer_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=1
)

transfer_accuracy_percent = (
    transfer_accuracy * 100
)

transfer_predictions = model.predict(
    x_test,
    batch_size=16,
    verbose=0
)

transfer_pred_classes = np.argmax(
    transfer_predictions,
    axis=1
)

transfer_correct = (
    transfer_pred_classes == y_test
)

transfer_correct_count = int(
    transfer_correct.sum()
)

transfer_failures = (
    len(y_test)
    - transfer_correct_count
)


# ============================================================
# BASELINE MODEL
# ============================================================

baseline_model_path = os.path.join(
    MODEL_DIR,
    "dog_breed_cnn.h5"
)

if not os.path.exists(
    baseline_model_path
):

    raise FileNotFoundError(
        "\nBaseline model not found:\n"
        + baseline_model_path
    )

print("\n[INFO] Loading baseline CNN...")

baseline_model = tf.keras.models.load_model(
    baseline_model_path,
    compile=False
)

baseline_predictions = baseline_model.predict(
    x_test,
    batch_size=16,
    verbose=0
)

baseline_pred_classes = np.argmax(
    baseline_predictions,
    axis=1
)

baseline_correct = (
    baseline_pred_classes == y_test
)

baseline_correct_count = int(
    baseline_correct.sum()
)

baseline_failures = (
    len(y_test)
    - baseline_correct_count
)

baseline_accuracy = (
    baseline_correct_count
    / len(y_test)
    * 100
)


# ============================================================
# REAL BEFORE → AFTER CHANGES
# ============================================================

wrong_to_correct = (
    (~baseline_correct)
    & transfer_correct
)

correct_to_wrong = (
    baseline_correct
    & (~transfer_correct)
)

wrong_to_wrong = (
    (~baseline_correct)
    & (~transfer_correct)
)

correct_to_correct = (
    baseline_correct
    & transfer_correct
)

wrong_to_correct_count = int(
    wrong_to_correct.sum()
)

correct_to_wrong_count = int(
    correct_to_wrong.sum()
)

wrong_to_wrong_count = int(
    wrong_to_wrong.sum()
)

correct_to_correct_count = int(
    correct_to_correct.sum()
)


# ============================================================
# FINAL RESULT
# ============================================================

accuracy_improvement = (
    transfer_accuracy_percent
    - baseline_accuracy
)

failure_reduction = (
    baseline_failures
    - transfer_failures
)


print("\n" + "=" * 70)
print("TRANSFER LEARNING RESULT")
print("=" * 70)

print("\nBEFORE - BASELINE CNN")
print(
    f"Accuracy : {baseline_accuracy:.2f}%"
)

print(
    f"Failures : {baseline_failures}"
)

print("\nAFTER - TRANSFER LEARNING")
print(
    f"Accuracy : {transfer_accuracy_percent:.2f}%"
)

print(
    f"Failures : {transfer_failures}"
)

print(
    "\nAccuracy improvement : "
    f"{accuracy_improvement:+.2f} percentage points"
)

print(
    "Failure reduction    : "
    f"{failure_reduction:+d}"
)

print("\nREAL PREDICTION CHANGES")
print("-" * 50)

print(
    "Wrong → Correct :",
    wrong_to_correct_count
)

print(
    "Correct → Wrong :",
    correct_to_wrong_count
)

print(
    "Wrong → Wrong   :",
    wrong_to_wrong_count
)

print(
    "Correct → Correct:",
    correct_to_correct_count
)


# ============================================================
# SAVE RESULT CSV
# ============================================================

result = pd.DataFrame(
    [
        {
            "test_samples":
                len(y_test),

            "baseline_accuracy":
                baseline_accuracy,

            "transfer_accuracy":
                transfer_accuracy_percent,

            "baseline_failures":
                baseline_failures,

            "transfer_failures":
                transfer_failures,

            "accuracy_improvement":
                accuracy_improvement,

            "failure_reduction":
                failure_reduction,

            "wrong_to_correct":
                wrong_to_correct_count,

            "correct_to_wrong":
                correct_to_wrong_count,

            "wrong_to_wrong":
                wrong_to_wrong_count,

            "correct_to_correct":
                correct_to_correct_count
        }
    ]
)

result.to_csv(
    RESULT_CSV,
    index=False
)

print(
    "\n[SAVED RESULT]",
    RESULT_CSV
)

print("\n" + "=" * 70)
print("DOG BREED TRANSFER LEARNING COMPLETED")
print("=" * 70)