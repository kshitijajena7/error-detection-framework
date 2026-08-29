import os
import numpy as np
import pandas as pd
import tensorflow as tf

from dog_breed_data_loader import load_data, CLASS_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "dog_breed_cnn.h5")
OUT = os.path.join(ROOT, "models", "dog_breed_cnn_mitigated.h5")
INTERVENTION = os.path.join(
    ROOT, "results", "dog_breed", "dog_breed_interventions.csv"
)

print("=" * 65)
print("DOG BREED MITIGATION / FINE-TUNING")
print("=" * 65)

# --------------------------------------------------
# LOAD ORIGINAL DATA
# --------------------------------------------------

x_train, y_train, x_val, y_val, x_test, y_test = load_data()

print(f"[INFO] Training samples : {len(x_train)}")
print(f"[INFO] Validation       : {len(x_val)}")
print(f"[INFO] Test             : {len(x_test)}")

# --------------------------------------------------
# LOAD BASELINE MODEL
# --------------------------------------------------

print("\n[INFO] Loading baseline model...")
model = tf.keras.models.load_model(MODEL, compile=False)

print("[INFO] Baseline model loaded.")

# --------------------------------------------------
# FIND HARD TRAINING EXAMPLES
# --------------------------------------------------

print("\n[INFO] Mining hard training examples...")

train_prob = model.predict(
    x_train,
    batch_size=16,
    verbose=1
)

train_pred = np.argmax(train_prob, axis=1)

hard = train_pred != y_train

x_hard = x_train[hard]
y_hard = y_train[hard]

print(f"[INFO] Hard training examples: {len(x_hard)}")

# --------------------------------------------------
# TARGETED AUGMENTATION
# --------------------------------------------------

print("\n[INFO] Applying targeted augmentation...")

augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomContrast(0.10)
])

augmented_images = augment(
    x_hard,
    training=True
).numpy()

# Combine original hard examples + augmented versions
x_target = np.concatenate(
    [x_hard, augmented_images],
    axis=0
)

y_target = np.concatenate(
    [y_hard, y_hard],
    axis=0
)

print(f"[INFO] Targeted samples: {len(x_target)}")

# --------------------------------------------------
# COMBINE WITH NORMAL TRAINING DATA
# --------------------------------------------------

x_finetune = np.concatenate(
    [x_train, x_target],
    axis=0
)

y_finetune = np.concatenate(
    [y_train, y_target],
    axis=0
)

print(f"[INFO] Final fine-tuning samples: {len(x_finetune)}")

# --------------------------------------------------
# FINE-TUNE EXISTING MODEL
# --------------------------------------------------

print("\n[INFO] Fine-tuning existing CNN...")

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=5,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        OUT,
        monitor="val_accuracy",
        save_best_only=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        patience=2,
        factor=0.3
    )
]

history = model.fit(
    x_finetune,
    y_finetune,
    validation_data=(x_val, y_val),
    epochs=15,
    batch_size=16,
    callbacks=callbacks,
    verbose=1
)

# --------------------------------------------------
# BEFORE / AFTER TEST EVALUATION
# --------------------------------------------------

print("\n" + "=" * 65)
print("MITIGATION EVALUATION")
print("=" * 65)

before_model = tf.keras.models.load_model(
    MODEL,
    compile=False
)

before_prob = before_model.predict(
    x_test,
    batch_size=16,
    verbose=0
)

after_model = tf.keras.models.load_model(
    OUT,
    compile=False
)

after_prob = after_model.predict(
    x_test,
    batch_size=16,
    verbose=0
)

before_pred = np.argmax(before_prob, axis=1)
after_pred = np.argmax(after_prob, axis=1)

before_correct = np.sum(
    before_pred == y_test
)

after_correct = np.sum(
    after_pred == y_test
)

total = len(y_test)

before_acc = before_correct / total * 100
after_acc = after_correct / total * 100

before_failures = total - before_correct
after_failures = total - after_correct

improvement = after_acc - before_acc

print(f"\nBEFORE MITIGATION")
print(f"Accuracy : {before_acc:.2f}%")
print(f"Failures : {before_failures}")

print(f"\nAFTER MITIGATION")
print(f"Accuracy : {after_acc:.2f}%")
print(f"Failures : {after_failures}")

print(f"\nAccuracy improvement : {improvement:+.2f}%")
print(
    f"Failure reduction    : "
    f"{before_failures - after_failures:+d}"
)

# --------------------------------------------------
# SAVE RESULT
# --------------------------------------------------

result = pd.DataFrame([{
    "test_samples": total,
    "before_accuracy": before_acc,
    "after_accuracy": after_acc,
    "before_failures": before_failures,
    "after_failures": after_failures,
    "accuracy_improvement": improvement,
    "failure_reduction":
        before_failures - after_failures
}])

result_path = os.path.join(
    ROOT,
    "results",
    "dog_breed",
    "dog_breed_before_after.csv"
)

result.to_csv(
    result_path,
    index=False
)

print(f"\n[SAVED] {OUT}")
print(f"[SAVED] {result_path}")

print("\n" + "=" * 65)
print("DOG BREED MITIGATION COMPLETED")
print("=" * 65)
