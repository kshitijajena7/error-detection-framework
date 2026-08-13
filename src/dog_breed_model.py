import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


# ============================
# Paths
# ============================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "dog_processed"
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "models"
)

FIGURE_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "figures",
    "dog_breeds"
)


os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# ============================
# Load processed data
# ============================

print("="*70)
print("DOG BREED CNN MODEL TRAINING")
print("="*70)


print("\n[INFO] Loading processed dog dataset...")


x_train = np.load(
    os.path.join(DATA_DIR,"x_train.npy")
)

y_train = np.load(
    os.path.join(DATA_DIR,"y_train.npy")
)

x_val = np.load(
    os.path.join(DATA_DIR,"x_val.npy")
)

y_val = np.load(
    os.path.join(DATA_DIR,"y_val.npy")
)

x_test = np.load(
    os.path.join(DATA_DIR,"x_test.npy")
)

y_test = np.load(
    os.path.join(DATA_DIR,"y_test.npy")
)

class_names = np.load(
    os.path.join(DATA_DIR,"class_names.npy"),
    allow_pickle=True
)


print("Train :", x_train.shape)
print("Val   :", x_val.shape)
print("Test  :", x_test.shape)

print("Classes:")
for i,c in enumerate(class_names):
    print(i,c)



# ============================
# CNN Model
# ============================

def build_model(num_classes):

    model = tf.keras.Sequential([

        tf.keras.layers.Conv2D(
            32,
            (3,3),
            activation="relu",
            input_shape=(128,128,3)
        ),

        tf.keras.layers.BatchNormalization(),

        tf.keras.layers.MaxPooling2D(),


        tf.keras.layers.Conv2D(
            64,
            (3,3),
            activation="relu"
        ),

        tf.keras.layers.BatchNormalization(),

        tf.keras.layers.MaxPooling2D(),


        tf.keras.layers.Conv2D(
            128,
            (3,3),
            activation="relu"
        ),

        tf.keras.layers.BatchNormalization(),

        tf.keras.layers.MaxPooling2D(),


        tf.keras.layers.Flatten(),


        tf.keras.layers.Dense(
            256,
            activation="relu"
        ),

        tf.keras.layers.Dropout(0.5),


        tf.keras.layers.Dense(
            num_classes,
            activation="softmax"
        )
    ])


    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0001
        ),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]
    )


    return model



model = build_model(len(class_names))


model.summary()



# ============================
# Callbacks
# ============================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(
            MODEL_DIR,
            "dog_breed_cnn.h5"
        ),

        save_best_only=True,

        monitor="val_accuracy",

        mode="max"
    ),


    tf.keras.callbacks.EarlyStopping(
        patience=10,

        restore_best_weights=True
    ),


    tf.keras.callbacks.ReduceLROnPlateau(
        patience=3,

        factor=0.3
    )

]



# ============================
# Training
# ============================

print("\n[INFO] Training started...")


history = model.fit(

    x_train,
    y_train,

    validation_data=(
        x_val,
        y_val
    ),

    epochs=50,

    batch_size=16,

    callbacks=callbacks
)



# ============================
# Evaluation
# ============================

print("\n[INFO] Evaluating model...")


loss,accuracy = model.evaluate(
    x_test,
    y_test
)


print(
    f"\nTest Accuracy : {accuracy*100:.2f}%"
)



# ============================
# Save graphs
# ============================

plt.figure(figsize=(8,5))

plt.plot(
    history.history["accuracy"],
    label="Train Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Dog Breed Model Accuracy")
plt.legend()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "training_accuracy.png"
    ),
    dpi=150
)

plt.close()



plt.figure(figsize=(8,5))

plt.plot(
    history.history["loss"],
    label="Train Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Dog Breed Model Loss")
plt.legend()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "training_loss.png"
    ),
    dpi=150
)

plt.close()



print("\n[SAVED]")
print("Model:")
print("models/dog_breed_cnn.h5")

print("\nFigures:")
print(
    "results/figures/dog_breeds/"
)

print("\nDOG BREED TRAINING COMPLETED")