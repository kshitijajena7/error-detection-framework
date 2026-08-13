

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.model_selection import train_test_split

np.random.seed(42)
tf.random.set_seed(42)


CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR   = os.path.join(PROJECT_ROOT, "results", "figures")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")



def load_raw_data():
    # """Download (once) and load CIFAR-10 from Keras dataset cache."""
    print("Loading CIFAR-10 …")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    return x_train, y_train, x_test, y_test



def print_dataset_statistics(x_train, y_train, x_test, y_test):
    print(f"\nTraining   : {x_train.shape}  Labels: {y_train.shape}")
    print(f"Test       : {x_test.shape}   Labels: {y_test.shape}")

    flat = y_train.flatten()
    unique, counts = np.unique(flat, return_counts=True)
    print("\nClass distribution (train):")
    for cls, cnt in zip(unique, counts):
        print(f"  {CLASS_NAMES[cls]:12s}: {cnt}")

    print(f"\nPixel range before normalisation: {x_train.min()} – {x_train.max()}")
    return {"train_shape": x_train.shape, "test_shape": x_test.shape,
            "class_counts": dict(zip([CLASS_NAMES[c] for c in unique], counts.tolist()))}



def visualize_samples(x_train, y_train, samples_per_class=5):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig, axes = plt.subplots(10, samples_per_class, figsize=(samples_per_class * 1.8, 18))
    flat = y_train.flatten()
    for cls in range(10):
        idx = np.where(flat == cls)[0][:samples_per_class]
        for col, i in enumerate(idx):
            ax = axes[cls, col]
            ax.imshow(x_train[i])
            ax.axis("off")
            if col == 0:
                ax.set_ylabel(CLASS_NAMES[cls], fontsize=9,
                              rotation=0, labelpad=45, va="center")
                ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
    plt.suptitle("CIFAR-10 Sample Images (5 per class)", y=1.01, fontsize=13)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "sample_grid.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved : results/figures/sample_grid.png")


def plot_class_distribution(y_train, y_test):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    tr = np.bincount(y_train.flatten())
    te = np.bincount(y_test.flatten())
    x  = np.arange(10); w = 0.35
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - w/2, tr, w, label="Train", color="#4C72B0")
    ax.bar(x + w/2, te, w, label="Test",  color="#DD8452")
    ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_ylabel("Images"); ax.set_title("CIFAR-10 Class Distribution")
    ax.legend(); plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "class_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved : results/figures/class_distribution.png")


def plot_pixel_distribution(x_train):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    colours = ["red", "green", "blue"]
    for ch, (ax, col) in enumerate(zip(axes, colours)):
        ax.hist(x_train[:, :, :, ch].ravel(), bins=50, color=col, alpha=0.7)
        ax.set_title(f"{col.capitalize()} channel"); ax.set_xlabel("Pixel value")
    plt.suptitle("Pixel Intensity Distribution per Channel (raw)")
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "pixel_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved : results/figures/pixel_distribution.png")


def preprocess_data(x_train, x_test):
    x_tr = x_train.astype("float32") / 255.0
    x_te = x_test.astype("float32")  / 255.0
    print(f"\nPixel range after  normalisation: {x_tr.min():.1f} – {x_tr.max():.1f}")
    return x_tr, x_te

def split_train_val(x_train, y_train, val_size=0.1):
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train, y_train, test_size=val_size,
        random_state=42, stratify=y_train.flatten()
    )
    print(f"Train : {x_tr.shape[0]} samples | Val : {x_val.shape[0]} samples")
    return x_tr, x_val, y_tr, y_val



def save_processed(x_tr, y_tr, x_val, y_val, x_test, y_test):
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    for arr, name in [(x_tr,"x_train"),(y_tr,"y_train"),
                      (x_val,"x_val"),(y_val,"y_val"),
                      (x_test,"x_test"),(y_test,"y_test")]:
        np.save(os.path.join(PROCESSED_DIR, f"{name}.npy"), arr)
    print(f"Saved : data/processed/  (6 .npy files)")


def run_module_1():
    x_train, y_train, x_test, y_test = load_raw_data()
    print_dataset_statistics(x_train, y_train, x_test, y_test)
    visualize_samples(x_train, y_train)
    plot_class_distribution(y_train, y_test)
    plot_pixel_distribution(x_train)
    x_tr_n, x_te_n = preprocess_data(x_train, x_test)
    x_tr, x_val, y_tr, y_val = split_train_val(x_tr_n, y_train)
    save_processed(x_tr, y_tr, x_val, y_val, x_te_n, y_test)
    return x_tr, y_tr, x_val, y_val, x_te_n, y_test


if __name__ == "__main__":
    run_module_1()