"""Shared, aspect-preserving context normalization for training and inference."""
from PIL import Image

PATCH = (192, 96)
CANVAS = 192

def normalize_patch(image):
    image = image.convert("RGB")
    if image.width > CANVAS or image.height > CANVAS:
        image.thumbnail((CANVAS, CANVAS), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (CANVAS, CANVAS), "white")
    canvas.paste(image, ((CANVAS-image.width)//2, (CANVAS-image.height)//2))
    return canvas
