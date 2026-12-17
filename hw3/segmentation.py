"""Three unsupervised methods; no human annotation enters this module."""
import numpy as np
from skimage.color import rgb2lab
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import pairwise_distances_argmin

METHODS = ("kmeans", "ward", "gmm")

def features(image, spatial_weight=0.0):

    h, w = image.shape[:2]

    lab = rgb2lab(image).reshape(-1, 3)

    color = lab / np.array([100.0, 128.0, 128.0])

    if spatial_weight == 0:
        return color

    y, x = np.indices((h, w), dtype=float)

    xy = np.column_stack((
        x.ravel() / max(w - 1, 1), #appiattisco matrice
        y.ravel() / max(h - 1, 1)
    ))

    return np.column_stack((
        color,
        spatial_weight * xy
    )) # affiancare due mat/vet


def segment(image, method, k, spatial_weight, cfg):

    # Feature extraction
    X = features(image, spatial_weight)

    # Reproducible pixel sampling
    rng = np.random.default_rng(cfg["seed"])

    indices = rng.choice(
        len(X),
        min(len(X), cfg["sample_size"]),
        replace=False
    )

    sample = X[indices]

    # K-Means
    if method == "kmeans":

        model = KMeans(
            n_clusters=k,
            init="k-means++",
            algorithm="lloyd",
            random_state=cfg["seed"],
            **cfg["kmeans"]
        )

        model.fit(sample)

        labels = model.predict(X)

    # Hierarchical Ward
    elif method == "ward":

        model = AgglomerativeClustering(
            n_clusters=k,
            linkage="ward"
        )

        sample_labels = model.fit_predict(sample)

        centers = np.array([
            sample[sample_labels == j].mean(axis=0)
            for j in range(k)
        ])

        labels = pairwise_distances_argmin(X, centers)

        labels[indices] = sample_labels

    # Gaussian Mixture Model
    elif method == "gmm":

        model = GaussianMixture(
            n_components=k,
            covariance_type="spherical",
            init_params="kmeans",
            random_state=cfg["seed"],
            **cfg["gmm"]
        )

        model.fit(sample)

        labels = model.predict(X)

    else:

        raise ValueError(f"Unknown method: {method}")

    return labels.reshape(image.shape[:2]),0