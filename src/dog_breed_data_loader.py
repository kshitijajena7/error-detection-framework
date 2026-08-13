"""
dog_breed_data_loader.py

Data loading and preprocessing pipeline for the Dog Breed Classification
dataset.

Dataset:
    10 dog breeds
    ~967 images

Classes:
    Beagle
    Boxer
    Bulldog
    Dachshund
    German_Shepherd
    Golden_Retriever
    Labrador_Retriever
    Poodle
    Rottweiler
    Yorkshire_Terrier

Pipeline:
    1. Load images from train/validation/test folders
    2. Resize images to 128 x 128
    3. Convert images to float32
    4. Normalize pixel values to [0, 1]
    5. Save processed NumPy arrays
    6. Generate dataset visualizations

IMPORTANT:
    This file is independent of the CIFAR-10 data_loader.py.
"""

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import tensorflow as tf

np.random.seed(42)
tf.random.set_seed(42)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DOG_DATASET_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "dog_breeds"
)

PROCESSED_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "dog_processed"
)

FIGURES_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "figures",
    "dog_breeds"
)


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_SIZE = (128, 128)

CLASS_NAMES = [
    "Beagle",
    "Boxer",
    "Bulldog",
    "Dachshund",
    "German_Shepherd",
    "Golden_Retriever",
    "Labrador_Retriever",
    "Poodle",
    "Rottweiler",
    "Yorkshire_Terrier",
]

NUM_CLASSES = len(CLASS_NAMES)

VALID_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
)


# ============================================================
# DIRECTORY CHECK
# ============================================================

def check_dataset_directory():
    """
    Verify that the dog-breed dataset exists and contains
    train, val and test directories.
    """

    print("=" * 70)
    print("DOG BREED DATASET CHECK")
    print("=" * 70)

    print(f"[INFO] Dataset directory:")
    print(f"       {DOG_DATASET_DIR}")

    if not os.path.exists(DOG_DATASET_DIR):
        raise FileNotFoundError(
            f"\nDog breed dataset not found:\n"
            f"{DOG_DATASET_DIR}\n\n"
            f"Make sure the prepared dataset exists in "
            f"data/dog_breeds/"
        )

    required_dirs = ["train", "validation", "test"]

    for split in required_dirs:

        split_dir = os.path.join(
            DOG_DATASET_DIR,
            split
        )

        if not os.path.exists(split_dir):
            raise FileNotFoundError(
                f"Missing directory:\n{split_dir}"
            )

        print(f"[OK] Found: {split}/")

    print()


# ============================================================
# FIND IMAGE FILES
# ============================================================

def get_image_files(directory):
    """
    Recursively collect supported image files.
    """

    image_files = []

    for root, _, files in os.walk(directory):

        for filename in files:

            if filename.lower().endswith(
                VALID_EXTENSIONS
            ):

                image_files.append(
                    os.path.join(root, filename)
                )

    return sorted(image_files)


# ============================================================
# LOAD ONE SPLIT
# ============================================================

def load_split(split_name):
    """
    Load one dataset split.

    Expected structure:

        data/dog_breeds/
            train/
                Beagle/
                Boxer/
                ...
            val/
                Beagle/
                Boxer/
                ...
            test/
                Beagle/
                Boxer/
                ...

    Returns:
        images
        labels
    """

    split_dir = os.path.join(
        DOG_DATASET_DIR,
        split_name
    )

    print(
        f"\n[INFO] Loading {split_name.upper()} data..."
    )

    images = []
    labels = []

    for class_index, class_name in enumerate(
        CLASS_NAMES
    ):

        class_dir = os.path.join(
            split_dir,
            class_name
        )

        if not os.path.exists(class_dir):

            print(
                f"[WARNING] Missing class directory: "
                f"{class_dir}"
            )

            continue

        files = get_image_files(
            class_dir
        )

        print(
            f"  {class_name:22s}: "
            f"{len(files):3d} images"
        )

        for image_path in files:

            try:

                image = tf.keras.utils.load_img(
                    image_path,
                    target_size=IMAGE_SIZE
                )

                image = tf.keras.utils.img_to_array(
                    image
                )

                images.append(image)
                labels.append(class_index)

            except Exception as e:

                print(
                    f"[WARNING] Could not load:"
                    f"\n           {image_path}"
                    f"\n           {e}"
                )

    if len(images) == 0:

        raise ValueError(
            f"No images were loaded from "
            f"{split_dir}"
        )

    images = np.asarray(
        images,
        dtype="float32"
    )

    labels = np.asarray(
        labels,
        dtype="int64"
    )

    print(
        f"[INFO] {split_name.capitalize()} loaded: "
        f"{len(images)} images"
    )

    return images, labels


# ============================================================
# LOAD COMPLETE DATASET
# ============================================================

def load_raw_data():
    """
    Load train, validation and test data.
    """

    check_dataset_directory()

    x_train, y_train = load_split(
        "train"
    )

    x_val, y_val = load_split(
        "validation"
    )

    x_test, y_test = load_split(
        "test"
    )

    return (
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
    )


# ============================================================
# DATASET STATISTICS
# ============================================================

def print_dataset_statistics(
    x_train,
    y_train,
    x_val,
    y_val,
    x_test,
    y_test,
):
    """
    Print dataset dimensions and class distribution.
    """

    print("\n")
    print("=" * 70)
    print("DOG BREED DATASET STATISTICS")
    print("=" * 70)

    print(
        f"\nImage size       : "
        f"{IMAGE_SIZE[0]} x {IMAGE_SIZE[1]}"
    )

    print(
        f"Number of classes: "
        f"{NUM_CLASSES}"
    )

    print(
        f"\nTraining images   : {len(x_train)}"
    )

    print(
        f"Validation images: {len(x_val)}"
    )

    print(
        f"Test images       : {len(x_test)}"
    )

    total = (
        len(x_train)
        + len(x_val)
        + len(x_test)
    )

    print(
        f"Total images      : {total}"
    )

    print(
        f"\nImage shape       : "
        f"{x_train.shape[1:]}"
    )

    print(
        f"Pixel range       : "
        f"{x_train.min():.0f} – "
        f"{x_train.max():.0f}"
    )

    print(
        "\nTraining class distribution:"
    )

    unique, counts = np.unique(
        y_train,
        return_counts=True
    )

    for cls, count in zip(
        unique,
        counts
    ):

        print(
            f"  {CLASS_NAMES[int(cls)]:22s}: "
            f"{int(count):3d}"
        )

    print(
        "\nValidation class distribution:"
    )

    unique, counts = np.unique(
        y_val,
        return_counts=True
    )

    for cls, count in zip(
        unique,
        counts
    ):

        print(
            f"  {CLASS_NAMES[int(cls)]:22s}: "
            f"{int(count):3d}"
        )

    print(
        "\nTest class distribution:"
    )

    unique, counts = np.unique(
        y_test,
        return_counts=True
    )

    for cls, count in zip(
        unique,
        counts
    ):

        print(
            f"  {CLASS_NAMES[int(cls)]:22s}: "
            f"{int(count):3d}"
        )


# ============================================================
# NORMALIZATION
# ============================================================

def preprocess_data(
    x_train,
    x_val,
    x_test,
):
    """
    Normalize RGB pixel values from [0,255]
    to [0,1].
    """

    print("\n")
    print("=" * 70)
    print("PREPROCESSING")
    print("=" * 70)

    print(
        f"\nPixel range before normalization:"
        f" {x_train.min():.0f} – "
        f"{x_train.max():.0f}"
    )

    x_train = (
        x_train.astype("float32") / 255.0
    )

    x_val = (
        x_val.astype("float32") / 255.0
    )

    x_test = (
        x_test.astype("float32") / 255.0
    )

    print(
        f"Pixel range after normalization:"
        f" {x_train.min():.1f} – "
        f"{x_train.max():.1f}"
    )

    print(
        "[INFO] Normalization completed."
    )

    return (
        x_train,
        x_val,
        x_test,
    )


# ============================================================
# SAMPLE VISUALIZATION
# ============================================================

def visualize_samples(
    x_train,
    y_train,
    samples_per_class=5,
):
    """
    Create a sample image grid for all dog breeds.
    """

    os.makedirs(
        FIGURES_DIR,
        exist_ok=True
    )

    print(
        "\n[INFO] Creating dog-breed sample grid..."
    )

    fig, axes = plt.subplots(
        NUM_CLASSES,
        samples_per_class,
        figsize=(
            samples_per_class * 2.2,
            NUM_CLASSES * 2.0
        )
    )

    axes = np.asarray(
        axes
    ).reshape(
        NUM_CLASSES,
        samples_per_class
    )

    for class_index in range(
        NUM_CLASSES
    ):

        indices = np.where(
            y_train == class_index
        )[0]

        selected = indices[
            :samples_per_class
        ]

        for column in range(
            samples_per_class
        ):

            ax = axes[
                class_index,
                column
            ]

            if column < len(selected):

                image = x_train[
                    selected[column]
                ]

                ax.imshow(
                    image.astype("uint8")
                )

            ax.axis("off")

            if column == 0:

                ax.set_ylabel(
                    CLASS_NAMES[
                        class_index
                    ],
                    fontsize=9,
                    rotation=0,
                    labelpad=65,
                    va="center"
                )

    plt.suptitle(
        "Dog Breed Dataset - Sample Images",
        fontsize=14,
        fontweight="bold"
    )

    plt.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "dog_breed_sample_grid.png"
    )

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"[SAVED] {path}"
    )


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

def plot_class_distribution(
    y_train,
    y_val,
    y_test,
):
    """
    Create class distribution chart.
    """

    os.makedirs(
        FIGURES_DIR,
        exist_ok=True
    )

    print(
        "[INFO] Creating class distribution chart..."
    )

    train_counts = np.bincount(
        y_train,
        minlength=NUM_CLASSES
    )

    val_counts = np.bincount(
        y_val,
        minlength=NUM_CLASSES
    )

    test_counts = np.bincount(
        y_test,
        minlength=NUM_CLASSES
    )

    x = np.arange(
        NUM_CLASSES
    )

    width = 0.25

    fig, ax = plt.subplots(
        figsize=(13, 6)
    )

    ax.bar(
        x - width,
        train_counts,
        width,
        label="Train"
    )

    ax.bar(
        x,
        val_counts,
        width,
        label="Validation"
    )

    ax.bar(
        x + width,
        test_counts,
        width,
        label="Test"
    )

    ax.set_xlabel(
        "Dog Breed"
    )

    ax.set_ylabel(
        "Number of Images"
    )

    ax.set_title(
        "Dog Breed Dataset Class Distribution"
    )

    ax.set_xticks(
        x
    )

    ax.set_xticklabels(
        CLASS_NAMES,
        rotation=45,
        ha="right"
    )

    ax.legend()

    plt.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "dog_breed_class_distribution.png"
    )

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"[SAVED] {path}"
    )


# ============================================================
# PIXEL DISTRIBUTION
# ============================================================

def plot_pixel_distribution(
    x_train
):
    """
    Plot RGB pixel distributions.
    """

    os.makedirs(
        FIGURES_DIR,
        exist_ok=True
    )

    print(
        "[INFO] Creating pixel distribution chart..."
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    pixels = x_train.reshape(
        -1,
        3
    )

    channel_names = [
        "Red",
        "Green",
        "Blue"
    ]

    for channel in range(3):

        ax.hist(
            pixels[:, channel],
            bins=50,
            alpha=0.5,
            label=channel_names[channel]
        )

    ax.set_title(
        "Dog Breed Dataset - RGB Pixel Distribution"
    )

    ax.set_xlabel(
        "Pixel Value"
    )

    ax.set_ylabel(
        "Frequency"
    )

    ax.legend()

    plt.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "dog_breed_pixel_distribution.png"
    )

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"[SAVED] {path}"
    )


# ============================================================
# SAVE PROCESSED DATA
# ============================================================

def save_processed_data(
    x_train,
    y_train,
    x_val,
    y_val,
    x_test,
    y_test,
):
    """
    Save processed dog-breed arrays separately
    from CIFAR-10.
    """

    os.makedirs(
        PROCESSED_DIR,
        exist_ok=True
    )

    print("\n")
    print(
        "=" * 70
    )
    print(
        "SAVING PROCESSED DOG-BREED DATA"
    )
    print(
        "=" * 70
    )

    arrays = [
        (x_train, "x_train"),
        (y_train, "y_train"),
        (x_val, "x_val"),
        (y_val, "y_val"),
        (x_test, "x_test"),
        (y_test, "y_test"),
    ]

    for array, name in arrays:

        path = os.path.join(
            PROCESSED_DIR,
            f"{name}.npy"
        )

        np.save(
            path,
            array
        )

        print(
            f"[SAVED] {path}"
        )

    # Save class names separately.
    class_names_path = os.path.join(
        PROCESSED_DIR,
        "class_names.npy"
    )

    np.save(
        class_names_path,
        np.asarray(
            CLASS_NAMES
        )
    )

    print(
        f"[SAVED] {class_names_path}"
    )


# ============================================================
# DATASET SUMMARY FILE
# ============================================================

def save_dataset_summary(
    x_train,
    y_train,
    x_val,
    y_val,
    x_test,
    y_test,
):
    """
    Save a human-readable dataset summary.
    """

    summary_path = os.path.join(
        PROCESSED_DIR,
        "dataset_summary.txt"
    )

    total = (
        len(x_train)
        + len(x_val)
        + len(x_test)
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "DOG BREED DATASET SUMMARY\n"
        )

        f.write(
            "=" * 60 + "\n\n"
        )

        f.write(
            f"Number of classes : {NUM_CLASSES}\n"
        )

        f.write(
            f"Total images      : {total}\n"
        )

        f.write(
            f"Training images   : {len(x_train)}\n"
        )

        f.write(
            f"Validation images : {len(x_val)}\n"
        )

        f.write(
            f"Test images       : {len(x_test)}\n"
        )

        f.write(
            f"Image size        : "
            f"{IMAGE_SIZE[0]} x "
            f"{IMAGE_SIZE[1]}\n"
        )

        f.write(
            "Normalization     : Pixel / 255.0\n"
        )

        f.write(
            "\nCLASS NAMES\n"
        )

        f.write(
            "-" * 60 + "\n"
        )

        for index, class_name in enumerate(
            CLASS_NAMES
        ):

            train_count = int(
                np.sum(
                    y_train == index
                )
            )

            val_count = int(
                np.sum(
                    y_val == index
                )
            )

            test_count = int(
                np.sum(
                    y_test == index
                )
            )

            f.write(
                f"{index}: {class_name:22s} "
                f"Train={train_count:3d} "
                f"Val={val_count:3d} "
                f"Test={test_count:3d}\n"
            )

    print(
        f"[SAVED] {summary_path}"
    )


# ============================================================
# MAIN MODULE
# ============================================================

def run_module_1():
    """
    Complete dog-breed data preparation pipeline.
    """

    print("\n")
    print("=" * 70)
    print(
        "DOG BREED DATASET PREPARATION"
    )
    print("=" * 70)

    print(
        f"\n[INFO] Source:"
    )

    print(
        f"       {DOG_DATASET_DIR}"
    )

    print(
        f"\n[INFO] Output:"
    )

    print(
        f"       {PROCESSED_DIR}"
    )

    print(
        f"\n[INFO] Classes: {NUM_CLASSES}"
    )

    for class_name in CLASS_NAMES:

        print(
            f"       - {class_name}"
        )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    (
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
    ) = load_raw_data()

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    print_dataset_statistics(
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
    )

    # --------------------------------------------------------
    # Visualizations
    # --------------------------------------------------------

    visualize_samples(
        x_train,
        y_train
    )

    plot_class_distribution(
        y_train,
        y_val,
        y_test
    )

    plot_pixel_distribution(
        x_train
    )

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    (
        x_train,
        x_val,
        x_test,
    ) = preprocess_data(
        x_train,
        x_val,
        x_test
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_processed_data(
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test
    )

    save_dataset_summary(
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print(
        "DOG BREED DATASET PREPARATION COMPLETED"
    )
    print("=" * 70)

    print(
        f"\nTotal images      : "
        f"{len(x_train) + len(x_val) + len(x_test)}"
    )

    print(
        f"Training images   : {len(x_train)}"
    )

    print(
        f"Validation images : {len(x_val)}"
    )

    print(
        f"Test images       : {len(x_test)}"
    )

    print(
        f"Image shape       : {x_train.shape[1:]}"
    )

    print(
        f"Number of classes : {NUM_CLASSES}"
    )

    print(
        "\nProcessed data:"
    )

    print(
        f"  {PROCESSED_DIR}"
    )

    print(
        "\nFigures:"
    )

    print(
        f"  {FIGURES_DIR}"
    )

    print(
        "\n[IMPORTANT] CIFAR-10 data/processed/ was NOT modified."
    )

    print(
        "[IMPORTANT] Existing CIFAR-10 results were NOT modified."
    )

    print()


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run_module_1()