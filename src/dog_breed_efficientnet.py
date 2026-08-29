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

MODEL_DIR = os.path.join(ROOT, "models")
RESULT_DIR = os.path.join(ROOT, "results", "dog_breed")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "dog_breed_efficientnet.h5"
)

RESULT_PATH = os.path.join(
    RESULT_DIR,
    "efficientnet_result.csv"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("DOG BREED — FINAL EFFICIENTNET EXPERIMENT")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

print("\n[INFO] Loading dataset...")

(
    x_train,
    y_train,
    x_val,
    y_val,
    x_test,
    y_test
) = load_data()

print("\nTrain      :", x_train.shape)
print("Validation :", x_val.shape)
print("Test       :", x_test.shape)
print("Classes    :", CLASS_NAMES)


# ============================================================
# DATA AUGMENTATION
# ============================================================

augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.12),
        tf.keras.layers.RandomContrast(0.12),
        tf.keras.layers.RandomTranslation(0.05, 0.05),
    ],
    name="augmentation"
)


# ============================================================
# LOAD EFFICIENTNETB0
# ============================================================

print(
    "\n[INFO] Loading ImageNet pretrained EfficientNetB0..."
)

base_model = tf.keras.applications.EfficientNetB0(
    input_shape=(128, 128, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False


# ============================================================
# BUILD MODEL
# ============================================================

inputs = tf.keras.Input(
    shape=(128, 128, 3)
)

x = augmentation(inputs)

# Data loader returns [0,1].
# EfficientNet preprocessing is built into the Keras model,
# so convert back to [0,255].

x = tf.keras.layers.Rescaling(
    255.0
)(x)

x = base_model(
    x,
    training=False
)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.BatchNormalization()(x)

x = tf.keras.layers.Dense(
    256,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(
    0.40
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
# STAGE 1
# ============================================================

print("\n" + "=" * 70)
print("STAGE 1 — CLASSIFICATION HEAD")
print("=" * 70)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-3
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

stage1_callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=5,
        restore_best_weights=True
    )
]

model.fit(
    x_train,
    y_train,
    validation_data=(x_val, y_val),
    epochs=15,
    batch_size=16,
    callbacks=stage1_callbacks,
    verbose=1
)


# ============================================================
# STAGE 2
# ============================================================

print("\n" + "=" * 70)
print("STAGE 2 — FINE-TUNING EFFICIENTNETB0")
print("=" * 70)

base_model.trainable = True

# Fine-tune only the last 40 layers.
for layer in base_model.layers[:-40]:
    layer.trainable = False

# Keep BatchNormalization layers frozen.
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

stage2_callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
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

model.fit(
    x_train,
    y_train,
    validation_data=(x_val, y_val),
    epochs=20,
    batch_size=16,
    callbacks=stage2_callbacks,
    verbose=1
)


# ============================================================
# SAVE MODEL
# ============================================================

model.save(
    MODEL_PATH
)

print(
    "\n[SAVED]",
    MODEL_PATH
)


# ============================================================
# LOAD BEST MODEL
# ============================================================

print(
    "\n[INFO] Loading saved EfficientNet model..."
)

best_model = tf.keras.models.load_model(
    MODEL_PATH
)

# IMPORTANT:
# Compile before evaluate().
best_model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)

loss, accuracy = best_model.evaluate(
    x_test,
    y_test,
    verbose=1
)

accuracy_percent = accuracy * 100

print(
    f"\nEfficientNet test accuracy: "
    f"{accuracy_percent:.2f}%"
)


# ============================================================
# TEST PREDICTIONS
# ============================================================

probabilities = best_model.predict(
    x_test,
    batch_size=16,
    verbose=0
)

predicted = np.argmax(
    probabilities,
    axis=1
)

correct = (
    predicted == y_test
)

correct_count = int(
    correct.sum()
)

failures = (
    len(y_test)
    - correct_count
)


# ============================================================
# LOAD BASELINE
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

print(
    "\n[INFO] Loading baseline CNN..."
)

baseline_model = tf.keras.models.load_model(
    baseline_model_path,
    compile=False
)

baseline_probabilities = (
    baseline_model.predict(
        x_test,
        batch_size=16,
        verbose=0
    )
)

baseline_predicted = np.argmax(
    baseline_probabilities,
    axis=1
)

baseline_correct = (
    baseline_predicted == y_test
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
# REAL PREDICTION CHANGES
# ============================================================

wrong_to_correct = (
    (~baseline_correct)
    & correct
)

correct_to_wrong = (
    baseline_correct
    & (~correct)
)

wrong_to_wrong = (
    (~baseline_correct)
    & (~correct)
)

correct_to_correct = (
    baseline_correct
    & correct
)

w2c = int(
    wrong_to_correct.sum()
)

c2w = int(
    correct_to_wrong.sum()
)

w2w = int(
    wrong_to_wrong.sum()
)

c2c = int(
    correct_to_correct.sum()
)


# ============================================================
# FINAL COMPARISON
# ============================================================

accuracy_improvement = (
    accuracy_percent
    - baseline_accuracy
)

failure_reduction = (
    baseline_failures
    - failures
)


print("\n" + "=" * 70)
print("FINAL EFFICIENTNET RESULT")
print("=" * 70)

print("\nBASELINE CNN")
print(
    f"Accuracy : {baseline_accuracy:.2f}%"
)

print(
    f"Failures : {baseline_failures}"
)

print("\nEFFICIENTNETB0")
print(
    f"Accuracy : {accuracy_percent:.2f}%"
)

print(
    f"Failures : {failures}"
)

print(
    f"\nAccuracy improvement : "
    f"{accuracy_improvement:+.2f} percentage points"
)

print(
    f"Failure reduction    : "
    f"{failure_reduction:+d}"
)

print("\nREAL PREDICTION CHANGES")
print("-" * 50)

print(
    "Wrong → Correct :",
    w2c
)

print(
    "Correct → Wrong :",
    c2w
)

print(
    "Wrong → Wrong   :",
    w2w
)

print(
    "Correct → Correct:",
    c2c
)


# ============================================================
# SAVE RESULT CSV
# ============================================================

result = pd.DataFrame(
    [
        {
            "test_samples": len(y_test),
            "baseline_accuracy": baseline_accuracy,
            "efficientnet_accuracy": accuracy_percent,
            "baseline_failures": baseline_failures,
            "efficientnet_failures": failures,
            "accuracy_improvement": accuracy_improvement,
            "failure_reduction": failure_reduction,
            "wrong_to_correct": w2c,
            "correct_to_wrong": c2w,
            "wrong_to_wrong": w2w,
            "correct_to_correct": c2c
        }
    ]
)

result.to_csv(
    RESULT_PATH,
    index=False
)

print(
    "\n[SAVED RESULT]",
    RESULT_PATH
)

print("\n" + "=" * 70)
print("FINAL EFFICIENTNET EXPERIMENT COMPLETED")
print("=" * 70)