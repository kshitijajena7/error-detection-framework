import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from dog_breed_data_loader import load_data, CLASS_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models")
FIG_DIR = os.path.join(ROOT, "results", "figures", "dog_breeds")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Load data
x_train, y_train, x_val, y_val, x_test, y_test = load_data()
class_names = np.array(CLASS_NAMES)

# CNN
model = tf.keras.Sequential([
    tf.keras.layers.Input((128, 128, 3)),
    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(128, 3, activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(len(class_names), activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Training
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        os.path.join(MODEL_DIR, "dog_breed_cnn.h5"),
        monitor="val_accuracy",
        save_best_only=True
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=10,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        patience=3,
        factor=0.3
    )
]

history = model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=50,
    batch_size=16,
    callbacks=callbacks
)

# Test
loss, acc = model.evaluate(x_test, y_test, verbose=1)
print(f"\nTest Accuracy: {acc * 100:.2f}%")

# Save graphs
for metric, name in [
    ("accuracy", "training_accuracy.png"),
    ("loss", "training_loss.png")
]:
    plt.figure(figsize=(7, 4))
    plt.plot(history.history[metric], label="Train")
    plt.plot(history.history[f"val_{metric}"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel(metric.title())
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close()

print("\nModel saved: models/dog_breed_cnn.h5")
print("Training completed.")