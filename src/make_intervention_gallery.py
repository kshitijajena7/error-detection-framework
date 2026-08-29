from pathlib import Path
from PIL import Image, ImageDraw
import math

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "dog_breed" / "intervention"
OUT = ROOT / "results" / "dog_breed" / "intervention_gallery.png"

files = sorted(SRC.glob("case_*.png"))

if not files:
    raise SystemExit(f"No case images found in: {SRC}")

thumb_w = 500
gap = 10
cols = 2
images = []

for f in files:
    im = Image.open(f).convert("RGB")
    ratio = thumb_w / im.width
    im = im.resize(
        (thumb_w, int(im.height * ratio)),
        Image.Resampling.LANCZOS
    )
    images.append(im)

cell_h = max(im.height for im in images)
rows = math.ceil(len(images) / cols)

gallery = Image.new(
    "RGB",
    (
        cols * thumb_w + (cols - 1) * gap,
        rows * cell_h + (rows - 1) * gap
    ),
    "white"
)

for i, im in enumerate(images):
    x = (i % cols) * (thumb_w + gap)
    y = (i // cols) * (cell_h + gap)
    gallery.paste(im, (x, y))

gallery.save(OUT)

print("=" * 60)
print("INTERVENTION COMPARISON GALLERY")
print("=" * 60)
print(f"Cases   : {len(files)}")
print(f"Saved   : {OUT}")