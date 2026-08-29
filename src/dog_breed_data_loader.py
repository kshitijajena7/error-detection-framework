import os
import numpy as np
import tensorflow as tf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "Dog_Breed_Failure_Dataset_Split")
OUT_DIR = os.path.join(ROOT, "data", "dog_breed_processed")

IMAGE_SIZE = (128, 128)

CLASS_NAMES = [
    "Alaskan_Malamute",
    "Doberman",
    "German_Shepherd",
    "Golden_Retriever",
    "Labrador_Retriever",
    "Siberian_Husky"
]


def load_split(split):
    images, labels = [], []

    for label, name in enumerate(CLASS_NAMES):
        folder = os.path.join(DATA_DIR, split, name)

        for file in os.listdir(folder):
            if file.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                try:
                    path = os.path.join(folder, file)
                    img = tf.keras.utils.load_img(
                        path, target_size=IMAGE_SIZE
                    )
                    images.append(
                        tf.keras.utils.img_to_array(img) / 255.0
                    )
                    labels.append(label)
                except Exception as e:
                    print("Skipping:", file, e)

    return np.array(images, dtype="float32"), np.array(labels)


def load_data():
    os.makedirs(OUT_DIR, exist_ok=True)

    data = {}

    for split in ["train", "validation", "test"]:
        x, y = load_split(split)
        data[split] = (x, y)

        name = "val" if split == "validation" else split
        np.save(os.path.join(OUT_DIR, f"x_{name}.npy"), x)
        np.save(os.path.join(OUT_DIR, f"y_{name}.npy"), y)

    np.save(
        os.path.join(OUT_DIR, "class_names.npy"),
        np.array(CLASS_NAMES)
    )

    print("\nDataset loaded and saved successfully")
    print("Train:", data["train"][0].shape, data["train"][1].shape)
    print("Validation:", data["validation"][0].shape, data["validation"][1].shape)
    print("Test:", data["test"][0].shape, data["test"][1].shape)
    print("Classes:", CLASS_NAMES)
    print("Saved:", OUT_DIR)

    return (
        *data["train"],
        *data["validation"],
        *data["test"]
    )


if __name__ == "__main__":
    load_data()