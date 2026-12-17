# Homework 3 — Image Segmentation

Reproducible BSDS500 experiment with K-means, hierarchical Ward and a spherical Gaussian mixture model (GMM), each using CIELAB alone and CIELAB + normalized coordinates. Graph cuts are optional in the assignment and are not implemented.

## Status

The experiment has been executed on BSDS500 (200 train, 100 validation, 200 test images). Selected hyperparameters, evaluation metrics, figures and the final PDF report are generated under `results/`. The raw BSDS500 dataset and `.venv` are **not** included in the repository.

## macOS setup

Install Python 3.12 from [https://www.python.org/downloads/macos/](https://www.python.org/downloads/macos/) (universal installer). Open Terminal and change to the project directory:

    cd /path/to/HW3
    python3.12 --version
    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

`results/environment.json` and `results/pip_freeze.txt` record the exact environment used. Do not use `sudo pip`.

## Dataset

Official source: [https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)

    mkdir -p data
    curl -fL '[https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz)' -o data/BSR_bsds500.tgz
    tar -xzf data/BSR_bsds500.tgz -C data
    ls data/BSR/BSDS500/data

If curl fails, download BSDS500 from the official resource page using your browser, move the archive into `data/`, and extract it. The expected root contains `images/{train,val,test}` and `groundTruth/{train,val,test}`. For other locations pass `--data /absolute/path/to/BSDS500/data` to the `run.py` and `figures.py` scripts. Keep the official split (200 train, 100 val, 200 test). The original BSDS dataset page [https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/) describes non-commercial research/educational use, citation and providing results to its creators. The BSDS500 page requests citing Arbelaez et al. (2011) and respecting its held-out protocol. No dataset redistribution is intended.

## Reproduction (from the project root)

You can run the full pipeline (`validate` -> `test` -> `figures.py` -> `report.py`) in one step with:

    python main.py

Or run each stage individually:

    python run.py demo
    open results/demo_train.png
    python run.py validate
    cat results/selected.json
    python run.py test
    python figures.py
    open results/test_metrics.png
    open results/example_high.png
    open results/example_low.png

`demo` only uses the first training image for development. `validate` evaluates the full 100-image validation set, chooses shared `k` and `lambda`, and saves the selection. `test` runs the six frozen variants on all 200 test images. Never adjust hyperparameters after inspecting test outputs. The test command refuses to overwrite a completed evaluation in the same results directory. To reproduce an already completed experiment from scratch without changing the configuration, use `--out results_reproduction` for all stages, including figures/report.

## Generate the report

Inspect the two extreme-agreement images (`results/example_high.png` and `results/example_low.png`). Observations are stored in `discussion.json` (`high` and `low` keys). To regenerate the PDF report:

    python report.py --author 'Your Name' --repository '[https://github.com/YOUR-USER/YOUR-REPO](https://github.com/YOUR-USER/YOUR-REPO)' --notes discussion.json
    open results/report.pdf

Replace the example URL and name with your actual details. Upload source code, `README.md`, `config.json`, `discussion.json`, metrics, generated plots and split/environment logs to the repository. Do not upload `.venv` or `data`.

## Design choices

- Images resized preserving aspect ratio to maximum side 160 pixels; bilinear RGB, nearest-neighbor reference labels. CIELAB divided by `(100, 128, 128)`. Position normalized to `[0, 1]` per axis, multiplied by `lambda`.
- All models fit a uniform sample of at most 1200 pixels (same seed and sample indices per image and variant), then label all pixels. K-means: Lloyd, k-means++, 3 starts, 100 iterations, `tol=1e-4`. Ward: sample-only hierarchical merging, stop at `k` clusters, extend to remaining pixels via nearest centroid; preserve training labels. GMM: spherical covariances, EM, k-means initialization, 2 starts, 100 iterations, `tol=1e-3`, `reg_covar=1e-6`. Spherical covariance avoids the feature-rescaling invariance of unconstrained Gaussian covariance.
- A region means a label class, potentially disconnected, as permitted by the assignment's instruction to use the cluster assignment as the segment label. No empty-label repair post-processing is applied (`repairs` is logged as `0`).
- Candidate `k` values: `6, 8, 12`; candidate `lambda` values: `0.25, 0.5, 1.0`. Select a single common pair by maximizing mean validation ARI across the six variants (ties favor lower `k`, then lower `lambda`). Validation selected `k = 6`, `lambda = 0.5` (`validation_mean_ari = 0.2777`).
- mIoU: one-to-one Hungarian region matching maximizing sum of IoUs, divided by `max(predicted, reference region count)`; unmatched regions have zero IoU. ARI: all resized pixels. Boundary F: 4-connected inner boundaries, symmetric nearest-boundary distance `<= 2` resized pixels, harmonic mean of precision and recall. This is a declared tolerance-based F-score, not the official BSDS boundary matching implementation. Scores are averaged across annotations per image, then equally across images.
- Runtime: features, sample, fit and assignment; excludes disk reads and evaluation. Seed `42` for Python, NumPy and scikit-learn, single numerical thread (`threadpoolctl`).

## Files and outputs

- `dati.py`: reads BSDS500 images and all human reference segmentations (nearest-neighbor resizing).
- `segmentation.py`: builds CIELAB / CIELAB+XY features and runs K-means, Ward and spherical GMM.
- `evaluation.py`: implements mIoU (Hungarian matching), ARI and tolerance-based Boundary F-score.
- `run.py`: orchestrates `demo`, `validate` and `test` stages with reproducibility logs.
- `main.py`: convenience wrapper to run `validate`, `test`, `figures.py` and `report.py` sequentially.
- `figures.py`: generates `test_metrics.png` and `example_{low,median,high}.png` from saved predictions.
- `report.py`: generates `results/report.pdf` directly from saved results and `discussion.json`.
- `config.json`: fixes the experimental protocol and hyperparameters.

After the run, `results/` contains: `splits.json`, `environment.json`, `pip_freeze.txt`, `config_used.json`, `val_per_image.csv`, `val_summary.csv`, `validation_candidates.csv`, `selected.json`, `test_per_image.csv`, `test_summary.csv`, `predictions/`, `examples.json`, `example_*.png`, `test_metrics.png`, `report.pdf`.

## References

- P. Arbelaez, M. Maire, C. Fowlkes and J. Malik. Contour Detection and Hierarchical Image Segmentation. IEEE TPAMI, 33(5), 898–916, 2011.
- D. Martin, C. Fowlkes, D. Tal and J. Malik. A Database of Human Segmented Natural Images and its Application to Evaluating Segmentation Algorithms and Measuring Ecological Statistics. ICCV, 2001.
- Scikit-learn clustering and mixture model documentation: [https://scikit-learn.org/stable/modules/clustering.html](https://scikit-learn.org/stable/modules/clustering.html) and [https://scikit-learn.org/stable/modules/mixture.html](https://scikit-learn.org/stable/modules/mixture.html).