from pathlib import Path
import math

from PIL import Image, ImageOps, ImageDraw, ImageFont


# =========================================================
# PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

# Original SHAP images
src = ROOT / "results" / "dog_breed" / "shap"

# All gallery files
out = ROOT / "results" / "dog_breed"

out.mkdir(parents=True, exist_ok=True)


# =========================================================
# GALLERY SETTINGS
# =========================================================

# Main comparison gallery
COMPARISON_COLUMNS = 3

# Smaller galleries
IMAGES_PER_GALLERY = 15
SMALL_GALLERY_COLUMNS = 3

THUMB_WIDTH = 500
THUMB_HEIGHT = 400

PADDING = 25
LABEL_HEIGHT = 45

BACKGROUND = "white"
BORDER = "black"
TEXT = "black"


# =========================================================
# FIND SHAP IMAGES
# =========================================================

images = sorted(
    [
        p for p in src.glob("*.png")
        if p.is_file()
        and "comparison_gallery" not in p.name.lower()
        and "gallery_" not in p.name.lower()
    ],
    key=lambda p: p.name.lower()
)


if not images:
    print(f"No SHAP images found in: {src}")
    raise SystemExit(1)


print(f"Found {len(images)} SHAP images.")


# =========================================================
# FONT
# =========================================================

try:
    font = ImageFont.truetype("arial.ttf", 22)
except OSError:
    font = ImageFont.load_default()


# =========================================================
# CREATE GALLERY FUNCTION
# =========================================================

def create_gallery(image_paths, output_file, columns):

    rows = math.ceil(len(image_paths) / columns)

    gallery_width = (
        columns * THUMB_WIDTH
        + (columns + 1) * PADDING
    )

    gallery_height = (
        rows * (THUMB_HEIGHT + LABEL_HEIGHT)
        + (rows + 1) * PADDING
    )

    gallery = Image.new(
        "RGB",
        (gallery_width, gallery_height),
        BACKGROUND
    )

    draw = ImageDraw.Draw(gallery)

    for index, image_path in enumerate(image_paths):

        row = index // columns
        column = index % columns

        x = PADDING + column * (THUMB_WIDTH + PADDING)

        y = (
            PADDING
            + row * (
                THUMB_HEIGHT
                + LABEL_HEIGHT
                + PADDING
            )
        )

        # -------------------------------------------------
        # OPEN IMAGE
        # -------------------------------------------------

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"Could not open {image_path}: {e}")
            continue

        # -------------------------------------------------
        # RESIZE WHILE PRESERVING ASPECT RATIO
        # -------------------------------------------------

        image.thumbnail(
            (THUMB_WIDTH, THUMB_HEIGHT),
            Image.Resampling.LANCZOS
        )

        # -------------------------------------------------
        # CENTER IMAGE ON WHITE CANVAS
        # -------------------------------------------------

        tile = Image.new(
            "RGB",
            (THUMB_WIDTH, THUMB_HEIGHT),
            "white"
        )

        paste_x = (
            THUMB_WIDTH - image.width
        ) // 2

        paste_y = (
            THUMB_HEIGHT - image.height
        ) // 2

        tile.paste(
            image,
            (paste_x, paste_y)
        )

        # -------------------------------------------------
        # BORDER
        # -------------------------------------------------

        tile = ImageOps.expand(
            tile,
            border=2,
            fill=BORDER
        )

        gallery.paste(
            tile,
            (x, y)
        )

        # -------------------------------------------------
        # IMAGE LABEL
        # -------------------------------------------------

        label = image_path.stem

        max_chars = 55

        if len(label) > max_chars:
            label = label[:max_chars - 3] + "..."

        bbox = draw.textbbox(
            (0, 0),
            label,
            font=font
        )

        text_width = bbox[2] - bbox[0]

        text_x = (
            x
            + (THUMB_WIDTH - text_width) // 2
        )

        text_y = y + THUMB_HEIGHT + 8

        draw.text(
            (text_x, text_y),
            label,
            fill=TEXT,
            font=font
        )

    # -----------------------------------------------------
    # SAVE
    # -----------------------------------------------------

    gallery.save(
        output_file,
        quality=95
    )

    print(
        f"Created: {output_file} "
        f"({len(image_paths)} images)"
    )


# =========================================================
# 1. CREATE MAIN COMPARISON GALLERY FIRST
# =========================================================

comparison_output = (
    out / "dog_breed_shap_comparison_gallery.png"
)

print()
print("Creating MAIN SHAP comparison gallery first...")

create_gallery(
    images,
    comparison_output,
    COMPARISON_COLUMNS
)


# =========================================================
# 2. CREATE SMALLER GALLERIES
# =========================================================

total_images = len(images)

number_of_galleries = math.ceil(
    total_images / IMAGES_PER_GALLERY
)

print()
print(
    f"Creating {number_of_galleries} smaller SHAP galleries "
    f"with up to {IMAGES_PER_GALLERY} images each..."
)


for gallery_number in range(
    1,
    number_of_galleries + 1
):

    start = (
        gallery_number - 1
    ) * IMAGES_PER_GALLERY

    end = min(
        start + IMAGES_PER_GALLERY,
        total_images
    )

    gallery_images = images[start:end]

    output_file = (
        out
        / f"dog_breed_shap_gallery_{gallery_number:02d}.png"
    )

    create_gallery(
        gallery_images,
        output_file,
        SMALL_GALLERY_COLUMNS
    )


# =========================================================
# FINISHED
# =========================================================

print()
print("========================================")
print("SHAP GALLERY CREATION COMPLETE")
print("========================================")
print(f"Total SHAP images : {total_images}")
print(f"Main gallery      : 1")
print(f"Split galleries   : {number_of_galleries}")
print(f"Output folder     : {out}")
print("========================================")

