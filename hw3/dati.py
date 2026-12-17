"""Read BSDS500 images and segmentations."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.io import loadmat

SPLITS = {"train": 200, "val": 100, "test": 200}


def list_images(root, split):
    return sorted((Path(root) / "images" / split).glob("*.jpg"))


def load_image(path, max_side):
    with Image.open(path) as source:
        image = source.convert("RGB")
        w, h = image.size
        scale = min(1.0, max_side / max(w, h))
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        image = image.resize(size, Image.Resampling.BILINEAR)
        return np.asarray(image), (w, h)


def load_references(root, split, image_id, original_size, shape):
    path = Path(root) / "groundTruth" / split / f"{image_id}.mat"
    # MATLAB cell array: each item is a struct with a Segmentation field.
    cells = loadmat(path, squeeze_me=True, struct_as_record=False)["groundTruth"]
    references = []
    for item in np.atleast_1d(cells).flat:
        labels = np.asarray(item.Segmentation, dtype=np.int32)
        if labels.shape != original_size[::-1]:     #inverte la tupla da h,w a w,h
            raise ValueError(f"Reference shape mismatch: {path}")
        h, w = shape
        resized = Image.fromarray(labels).resize((w, h), Image.Resampling.NEAREST)
        references.append(np.asarray(resized, dtype=np.int32))
    if not references:
        raise ValueError(f"No references: {path}")
    return references
