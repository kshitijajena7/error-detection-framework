import os
import numpy as np
import pandas as pd
import tensorflow as tf

from dog_breed_data_loader import load_data, CLASS_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "dog_breed")

BASE = os.path.join(
    ROOT, "models", "dog_breed_cnn_targeted.h5"
)

OUT = os.path.join(
    ROOT, "models", "dog_breed_cnn_golden.h5"
)

PRED = os.path.join(
    RESULTS, "predictions_full.csv"
)

print("=" * 65)
print("DOG BREED GOLDEN RETRIEVER TARGETED MITIGATION")
print("=" * 65)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

x_train, y_train, x_val, y_val, x_test, y_test = load_data()

df = pd.read_csv(PRED)

failures = df[
    df["correct"] == False
].copy()

golden_failures = failures[
    (failures["actual_class"] == "Golden_Retriever") |
    (failures["predicted_class"] == "Golden_Retriever")
]

print(
    f"\nGolden-related failures: "
    f"{len(golden_failures)}"
)

print(
    golden_failures[
        [
            "sample_index",
            "actual_class",
            "predicted_class",
            "confidence"
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# TARGET GOLDEN + CONFUSED BREEDS
# --------------------------------------------------

target_breeds = {
    "Golden_Retriever",
    "German_Shepherd",
    "Labrador_Retriever",
    "Siberian_Husky"
}

target_indices = [
    CLASS_NAMES.index(x)
    for x in target_breeds
]

print("\nTarget breeds:")

for breed in sorted(target_breeds):
    print(" -", breed)

# --------------------------------------------------
# TARGET TRAINING DATA
# --------------------------------------------------

mask = np.isin(
    y_train,
    target_indices
)

x_target = x_train[mask]
y_target = y_train[mask]

print(
    f"\nTarget training images: "
    f"{len(x_target)}"
)

# --------------------------------------------------
# AUGMENT
# --------------------------------------------------

augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.10),
    tf.keras.layers.RandomZoom(0.12),
    tf.keras.layers.RandomContrast(0.12),
    tf.keras.layers.RandomTranslation(
        0.08, 0.08
    )
])

x_aug = augment(
    x_target,
    training=True
).numpy()

# More weight to targeted examples
x_targeted = np.concatenate(
    [x_target, x_aug, x_aug],
    axis=0
)

y_targeted = np.concatenate(
    [y_target, y_target, y_target],
    axis=0
)

x_final = np.concatenate(
    [x_train, x_targeted],
    axis=0
)

y_final = np.concatenate(
    [y_train, y_targeted],
    axis=0
)

print(
    f"Final training images: "
    f"{len(x_final)}"
)

# --------------------------------------------------
# LOAD CURRENT BEST MODEL
# --------------------------------------------------

print("\n[INFO] Loading targeted model...")

model = tf.keras.models.load_model(
    BASE,
    compile=False
)

# --------------------------------------------------
# FINE-TUNE
# --------------------------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=5e-6
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        OUT,
        monitor="val_accuracy",
        save_best_only=True
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=4,
        restore_best_weights=True
    )
]

print("\n[INFO] Fine-tuning Golden Retriever confusion...")

model.fit(
    x_final,
    y_final,
    validation_data=(x_val, y_val),
    epochs=10,
    batch_size=16,
    callbacks=callbacks,
    verbose=1
)

# --------------------------------------------------
# BEFORE / AFTER
# --------------------------------------------------

before_model = tf.keras.models.load_model(
    BASE,
    compile=False
)

after_model = tf.keras.models.load_model(
    OUT,
    compile=False
)

before_prob = before_model.predict(
    x_test,
    verbose=0
)

after_prob = after_model.predict(
    x_test,
    verbose=0
)

before_pred = np.argmax(
    before_prob,
    axis=1
)

after_pred = np.argmax(
    after_prob,
    axis=1
)

# --------------------------------------------------
# GOLDEN-RELATED RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("GOLDEN RETRIEVER BEFORE vs AFTER")
print("=" * 65)

for i in range(len(y_test)):

    actual = CLASS_NAMES[int(y_test[i])]
    before = CLASS_NAMES[int(before_pred[i])]
    after = CLASS_NAMES[int(after_pred[i])]

    # Show cases involving Golden Retriever
    if (
        actual == "Golden_Retriever"
        or before == "Golden_Retriever"
        or after == "Golden_Retriever"
    ):

        before_ok = before == actual
        after_ok = after == actual

        if not before_ok or not after_ok:

            print(
                f"\nSample {i}"
            )

            print(
                f"Actual : {actual}"
            )

            print(
                f"Before : {before} "
                f"{'OK' if before_ok else 'WRONG'}"
            )

            print(
                f"After  : {after} "
                f"{'OK' if after_ok else 'WRONG'}"
            )

# --------------------------------------------------
# OVERALL RESULT
# --------------------------------------------------

before_correct = (
    before_pred == y_test
)

after_correct = (
    after_pred == y_test
)

before_acc = (
    before_correct.mean() * 100
)

after_acc = (
    after_correct.mean() * 100
)

print("\n" + "=" * 65)
print("OVERALL RESULT")
print("=" * 65)

print(
    f"Before accuracy : {before_acc:.2f}%"
)

print(
    f"After accuracy  : {after_acc:.2f}%"
)

print(
    f"Improvement     : "
    f"{after_acc - before_acc:+.2f}%"
)

print(
    f"Failures before : "
    f"{len(y_test) - before_correct.sum()}"
)

print(
    f"Failures after  : "
    f"{len(y_test) - after_correct.sum()}"
)

print(
    f"\n[SAVED] {OUT}"
)

print("\n" + "=" * 65)
print("GOLDEN RETRIEVER MITIGATION COMPLETED")
print("=" * 65)