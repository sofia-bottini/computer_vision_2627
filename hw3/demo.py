from pathlib import Path
import matplotlib.pyplot as plt

from dati import list_images, load_image, load_references
from segmentation import segment_kmeans


ROOT = (
    Path(__file__).resolve().parent
    / "data/BSR/BSDS500/data"
)

images = list_images(ROOT, "train")

path = images[0]

image, original_size = load_image(path, 160)

references = load_references(
    ROOT,
    "train",
    path.stem,
    original_size,
    image.shape[:2]
)

color_only = segment_kmeans(
    image,
    k=8,
    spatial_weight=0
)

color_position = segment_kmeans(
    image,
    k=8,
    spatial_weight=0.5
)

fig, axes = plt.subplots(1, 4, figsize=(16, 5))

axes[0].imshow(image)
axes[0].set_title("Original image")

axes[1].imshow(
    references[0],
    cmap="tab20",
    interpolation="nearest"
)
axes[1].set_title("Ground Truth")

axes[2].imshow(
    color_only,
    cmap="tab20",
    interpolation="nearest"
)
axes[2].set_title("K-Means: Color")

axes[3].imshow(
    color_position,
    cmap="tab20",
    interpolation="nearest"
)
axes[3].set_title("K-Means: Color + Position")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()