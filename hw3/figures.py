"""Regenerate plots from saved test predictions and metrics, without refitting."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from dati import load_image, load_references
from segmentation import METHODS

HERE = Path(__file__).resolve().parent
NAMES = {"kmeans": "K-means", "ward": "Ward", "gmm": "GMM"}
ORDER = [(m, v) for m in METHODS for v in ("color", "color_xy")]

def plot_labels(ax, labels):
    _, ids = np.unique(labels, return_inverse=True)
    n = int(ids.max()) + 1
    cmap = ListedColormap(plt.cm.hsv(np.linspace(0, 0.9, n)))
    ax.imshow(
        ids.reshape(labels.shape),
        cmap=cmap,
        vmin=0,
        vmax=max(n - 1, 1),
        interpolation="nearest",
    )

def demo_figure(image, ref, predictions, path):
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.2), layout="constrained")
    ax = axes.ravel()
    ax[0].imshow(image)
    ax[0].set_title("Input RGB")
    plot_labels(ax[1], ref)
    ax[1].set_title("Human reference #1")
    for a, pred, (m, v) in zip(ax[2:], predictions, ORDER):
        plot_labels(a, pred)
        a.set_title(NAMES[m] + (" + XY" if v == "color_xy" else " color"))
    for a in ax:
        a.axis("off")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def generate(root, out):
    rows = read_csv(out / "test_per_image.csv")
    cfg = json.loads((out / "config_used.json").read_text())
    groups = {}
    for row in rows:
        groups.setdefault(row["image_id"], []).append(float(row["ari"]))
    ranked = sorted(groups, key=lambda i: (np.mean(groups[i]), i))
    examples = {"low": ranked[0], "median": ranked[len(ranked)//2], "high": ranked[-1]}
    for case, iid in examples.items():
        image, size = load_image(root / "images/test" / f"{iid}.jpg", cfg["max_side"])
        refs = load_references(root, "test", iid, size, image.shape[:2])
        pred = [np.load(out / "predictions" / f"{iid}_{m}_{v}.npy") for m, v in ORDER]
        demo_figure(image, refs[0], pred, out / f"example_{case}.png")
    (out / "examples.json").write_text(json.dumps({case: {"id": iid, "mean_ari": float(np.mean(groups[iid]))} for case, iid in examples.items()}, indent=2))
    summary = {(r["method"], r["variant"]): r for r in read_csv(out / "test_summary.csv")}
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    x = np.arange(len(ORDER))
    for i, (metric, label) in enumerate((("miou", "mIoU"), ("ari", "ARI"), ("boundary_f", "Boundary F"))):
        ax.bar(x + (i-1)*0.25, [float(summary[o][metric]) for o in ORDER], width=0.25, label=label)
    ax.set_xticks(x, [NAMES[m] + ("\n+ XY" if v == "color_xy" else "\ncolor") for m, v in ORDER])
    ax.set_ylabel("Mean score over test images")
    ax.legend()
    fig.savefig(out / "test_metrics.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=HERE / "data/BSR/BSDS500/data")
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    generate(a.data, a.out)
