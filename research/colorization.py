"""Small CPU-friendly experiment in grayscale-to-RGB ambiguity."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

LUMA = np.array([0.299, 0.587, 0.114])
SIZE = 32


def grayscale(rgb):
    return rgb @ LUMA


def rgb_from_gray(gray, red, blue):
    # Choose the green residual to preserve luminance exactly.
    green = -(LUMA[0] * red + LUMA[2] * blue) / LUMA[1]
    return gray[..., None] + np.stack((red, green, blue), axis=-1)


def generate_scenes(count=180, seed=41):
    """Fictitious landscapes with randomized geometry and ambiguous object hues."""
    if count < 10:
        raise ValueError("At least ten independent scenes are required")
    rng = np.random.default_rng(seed)
    y, x = np.indices((SIZE, SIZE)) / (SIZE - 1)
    scenes = []
    for _ in range(count):
        horizon = rng.uniform(0.40, 0.65)
        sky = y < horizon + 0.025 * np.sin(x * 8 + rng.uniform(0, 6))
        gray = np.where(sky, 0.66 - 0.12 * y, 0.40 + 0.10 * y)
        gray += rng.normal(0, 0.025, gray.shape)
        red = np.where(sky, -0.07, 0.02) + rng.normal(0, 0.018)
        blue = np.where(sky, 0.15, -0.11) + rng.normal(0, 0.018)
        for _ in range(3):
            cx, cy = rng.uniform(0.12, 0.88, 2)
            radius = rng.uniform(0.08, 0.20)
            mask = (x - cx) ** 2 + (y - cy) ** 2 < radius**2
            # Hue is sampled independently of object intensity: it cannot
            # be recovered uniquely from the grayscale input.
            gray[mask] = rng.uniform(0.38, 0.68) + rng.normal(0, 0.015, mask.sum())
            red[mask] = rng.uniform(-0.15, 0.15)
            blue[mask] = rng.uniform(-0.15, 0.15)
        scenes.append(np.clip(rgb_from_gray(gray, red, blue), 0, 1))
    return np.stack(scenes)


def scene_split(count, seed=19):
    if count < 10:
        raise ValueError("At least ten scenes are required")
    order = np.random.default_rng(seed).permutation(count)
    train_end, val_end = int(0.6 * count), int(0.8 * count)
    return order[:train_end], order[train_end:val_end], order[val_end:]


def local_mean(gray, radius):
    padded = np.pad(gray, ((0, 0), (radius, radius), (radius, radius)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (2 * radius + 1, 2 * radius + 1), axis=(1, 2)
    )
    return windows.mean(axis=(-1, -2))


def features(gray):
    if gray.ndim != 3 or not np.isfinite(gray).all() or np.any((gray < 0) | (gray > 1)):
        raise ValueError("Expected finite normalized grayscale batch (N, H, W)")
    if min(gray.shape) < 1:
        raise ValueError("Empty grayscale batch")
    y = np.broadcast_to(np.linspace(0, 1, gray.shape[1])[None, :, None], gray.shape)
    m1, m3 = local_mean(gray, 1), local_mean(gray, 3)
    return np.stack(
        (np.ones_like(gray), gray, y, gray * y, y**2,
         np.maximum(gray - 0.45, 0), np.maximum(y - 0.5, 0),
         m1, m3, gray - m1, gray - m3), axis=-1
    )


def fit_colorizer(rgb, penalty):
    """Fit regularized least squares for two chroma residual channels."""
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Penalty must be positive and finite")
    gray = grayscale(rgb)
    x = features(gray).reshape(-1, 11)
    target = (rgb[..., [0, 2]] - gray[..., None]).reshape(-1, 2)
    regularizer = np.eye(x.shape[1]) * penalty
    regularizer[0, 0] = 0  # Do not shrink the intercept.
    return np.linalg.solve(x.T @ x / len(x) + regularizer, x.T @ target / len(x))


def predict(gray, weights):
    chroma = features(gray) @ weights
    return np.clip(rgb_from_gray(gray, chroma[..., 0], chroma[..., 1]), 0, 1)


def evaluate(target, prediction):
    if target.shape != prediction.shape or target.ndim != 4 or target.shape[-1] != 3:
        raise ValueError("Expected matching RGB scene batches")
    if target.size == 0 or not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise ValueError("Expected nonempty finite RGB scene batches")
    error = target - prediction
    mse = float(np.mean(error**2))
    per_scene = np.mean(np.abs(error), axis=(1, 2, 3))
    chroma_error = error - grayscale(error)[..., None]
    return {
        "rgb_mae": float(per_scene.mean()),
        "rgb_rmse": float(np.sqrt(mse)),
        "psnr_db": float(-10 * np.log10(mse)) if mse > 0 else None,
        "chroma_rmse": float(np.sqrt(np.mean(chroma_error**2))),
        "luma_mae": float(np.mean(np.abs(grayscale(error)))),
        "scene_mae_p90": float(np.quantile(per_scene, 0.9)),
    }


def benchmark(count=180, seed=41):
    scenes = generate_scenes(count, seed)
    train, val, test = scene_split(count)
    # Choose the penalty using validation scenes only, never test pixels.
    scores = []
    for penalty in (0.0001, 0.001, 0.01, 0.1):
        weights = fit_colorizer(scenes[train], penalty)
        score = evaluate(scenes[val], predict(grayscale(scenes[val]), weights))["rgb_mae"]
        scores.append((score, penalty))
    best_score, penalty = min(scores)
    weights = fit_colorizer(scenes[train], penalty)
    target = scenes[test]
    gray = grayscale(target)
    baseline = np.repeat(gray[..., None], 3, axis=-1)
    prediction = predict(gray, weights)
    result = {
        "source": "synthetic procedural landscapes; no external data",
        "seed": seed,
        "split_seed": 19,
        "scenes": {"train": len(train), "validation": len(val), "test": len(test)},
        "selected_penalty": penalty,
        "validation_rgb_mae": best_score,
        "test": {"grayscale": evaluate(target, baseline), "local_ridge": evaluate(target, prediction)},
    }
    return result, baseline, prediction, target


def save_preview(path, baseline, prediction, target):
    # Four held-out scenes; columns are input, predicted RGB, and target.
    rows = [np.concatenate((a, b, c), axis=1)
            for a, b, c in zip(baseline[:4], prediction[:4], target[:4])]
    image = Image.fromarray(np.rint(np.concatenate(rows) * 255).astype(np.uint8))
    image.resize((image.width * 4, image.height * 4), Image.Resampling.NEAREST).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=180)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    result, baseline, prediction, target = benchmark(args.scenes, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (args.output / "metrics.json").write_text(report, encoding="utf-8")
    save_preview(args.output / "preview.png", baseline, prediction, target)
    print(report, end="")


if __name__ == "__main__":
    main()
