"""Run train sanity checks, validation selection and final held-out evaluation."""
import argparse
import csv
import hashlib
import importlib.metadata as md
import json
import platform
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from dati import SPLITS, list_images, load_image, load_references
from segmentation import METHODS, segment
from evaluation import evaluate

HERE = Path(__file__).resolve().parent

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def manifest(root, out, cfg):
    info = {}
    for split, expected in SPLITS.items():
        paths = list_images(root, split)
        if len(paths) != expected:
            raise ValueError(f"{split}: expected {expected} JPG images, found {len(paths)}. Check --data path.")
        ids = [p.stem for p in paths]
        if len(set(ids)) != expected:
            raise ValueError(f"Duplicate IDs in {split}")
        info[split] = ids
    if len(set(sum(info.values(), []))) != sum(SPLITS.values()):
        raise ValueError("Splits overlap")
    if (out / "splits.json").exists() and json.loads((out / "splits.json").read_text()) != info:
        raise ValueError("Dataset IDs differ from saved manifest; use a new output directory.")
    write_json(out / "splits.json", info)
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
           "packages": {p: md.version(p) for p in ("numpy", "scipy", "scikit-learn", "scikit-image", "Pillow", "matplotlib", "reportlab", "threadpoolctl")}}
    write_json(out / "environment.json", env)
    write_json(out / "config_used.json", cfg)
    (out / "pip_freeze.txt").write_text(__import__("subprocess").check_output([sys.executable, "-m", "pip", "freeze"], text=True))


def evaluate_image(root, split, path, configs, cfg, save_dir=None):
    image, original_size = load_image(path, cfg["max_side"])
    rows = []
    # Predict all variants before opening any annotation of this image.
    predictions = []
    for method, k, weight in configs:
        start = time.perf_counter()
        pred, repairs = segment(image, method, k, weight, cfg)
        elapsed = time.perf_counter() - start
        predictions.append((method, k, weight, pred, repairs, elapsed))
    refs = load_references(root, split, path.stem, original_size, image.shape[:2])
    for method, k, weight, pred, repairs, elapsed in predictions:
        row = dict(image_id=path.stem, method=method, variant="color" if weight == 0 else "color_xy",
                   k=k, spatial_weight=weight, **evaluate(pred, refs, cfg["boundary_tolerance_px"]),
                   runtime_s=elapsed, regions=int(np.unique(pred).size), repairs=repairs,
                   references=len(refs), original_width=original_size[0], original_height=original_size[1],
                   width=image.shape[1], height=image.shape[0])
        rows.append(row)
        if save_dir is not None:
            np.save(save_dir / f"{path.stem}_{method}_{row['variant']}.npy", pred.astype(np.uint8))
    return rows


def aggregate(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    metrics = ("miou", "ari", "boundary_f", "runtime_s", "regions", "repairs")
    return [dict(zip(keys, key), images=len(group), **{m: float(np.mean([r[m] for r in group])) for m in metrics},
                 ari_std=float(np.std([r["ari"] for r in group], ddof=1)) if len(group) > 1 else 0.0)
            for key, group in sorted(groups.items())]

def select(rows, cfg):
    # 1. costruisci il dizionario means
    means = {}
    for r in aggregate(rows, ("method", "k", "spatial_weight")):
        key = (r["method"], r["k"], r["spatial_weight"])
        means[key] = r["ari"]

    # 2. inizializza candidates
    candidates = []

    # 3. doppio ciclo for su k e weight
    for k in cfg["k_grid"]:
        for weight in cfg["lambda_grid"]:
            scores = []
            for m in METHODS:
                for w in (0, weight):
                    scores.append(means[(m, k, w)])
            score = float(np.mean(scores))
            candidates.append({
                "k": k,
                "spatial_weight": weight,
                "validation_mean_ari": score,
            })

    # 4. trova il migliore (massimo ARI, poi minimo k, poi minimo weight)
    best = min(candidates, key=lambda x: (-x["validation_mean_ari"], x["k"], x["spatial_weight"]))

    # 5. restituisci entrambi
    return best, candidates

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["demo", "validate", "test"])
    parser.add_argument("--data", type=Path, default=HERE / "data/BSR/BSDS500/data")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    cfg = json.loads((HERE / "config.json").read_text())
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    selection_path = out / "selected.json"
    with threadpool_limits(limits=1):
        if args.stage == "demo":
            # Train-only development; a single image, not a reported test result.
            from figures import demo_figure
            paths = list_images(args.data, "train")
            if not paths:
                raise ValueError(f"No train images under {args.data}/images/train")
            image, original_size = load_image(paths[0], cfg["max_side"])
            pred = [segment(image, m, 8, w, cfg)[0] for m in METHODS for w in (0, 0.5)]
            refs = load_references(args.data, "train", paths[0].stem, original_size, image.shape[:2])
            demo_figure(image, refs[0], pred, out / "demo_train.png")
            print("Train image:", paths[0].stem, "shape:", image.shape, "references:", len(refs))
            print("Saved", out / "demo_train.png")
            return
        if args.stage == "validate":
            if (out / "test_summary.csv").exists():
                raise ValueError("Test already completed here. Do not tune on test results.")
            manifest(args.data, out, cfg)
            configs = [(m, k, w) for m in METHODS for k in cfg["k_grid"] for w in (0, *cfg["lambda_grid"])]
            split = "val"
            save_dir = None
        else:
            if not selection_path.exists():
                raise ValueError("Run validate first.")
            if (out / "test_summary.csv").exists():
                raise ValueError("Test already completed. Use figures.py/report.py to regenerate outputs.")
            chosen = json.loads(selection_path.read_text())
            if chosen["config_hash"] != config_hash(cfg):
                raise ValueError("Config changed after validation; do not evaluate with changed settings.")
            manifest(args.data, out, cfg)
            configs = [(m, chosen["k"], w) for m in METHODS for w in (0, chosen["spatial_weight"])]
            split = "test"
            save_dir = out / "predictions"
            save_dir.mkdir(exist_ok=True)
        rows = []
        paths = list_images(args.data, split)
        for i, path in enumerate(paths, 1):
            rows.extend(evaluate_image(args.data, split, path, configs, cfg, save_dir))
            if i == 1 or i % 10 == 0 or i == len(paths):
                print(f"{split}: {i}/{len(paths)}", flush=True)
        write_csv(out / f"{split}_per_image.csv", rows)
        summary = aggregate(rows, ("method", "variant", "k", "spatial_weight"))
        write_csv(out / f"{split}_summary.csv", summary)
        if split == "val":
            best, candidates = select(rows, cfg)
            write_csv(out / "validation_candidates.csv", candidates)
            write_json(selection_path, dict(best, config_hash=config_hash(cfg), selection_rule="Maximum mean ARI over all six variants; ties favor smaller k and lambda."))
            print("Selected:", best)
        else:
            for r in summary:
                print(r["method"], r["variant"], f"mIoU={r['miou']:.3f} ARI={r['ari']:.3f} BF={r['boundary_f']:.3f}")


if __name__ == "__main__":
    main()
