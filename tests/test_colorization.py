import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from research.colorization import (
    benchmark,
    evaluate,
    features,
    fit_colorizer,
    generate_scenes,
    grayscale,
    predict,
    rgb_from_gray,
    save_preview,
    scene_split,
)


class ColorizationTests(unittest.TestCase):
    def test_synthetic_scenes_are_deterministic_and_normalized(self):
        scenes = generate_scenes(12, 4)
        np.testing.assert_array_equal(scenes, generate_scenes(12, 4))
        self.assertEqual(scenes.shape, (12, 32, 32, 3))
        self.assertTrue(np.all((scenes >= 0) & (scenes <= 1)))
        self.assertFalse(np.array_equal(scenes, generate_scenes(12, 5)))

    def test_scene_split_is_disjoint_and_exhaustive(self):
        train, val, test = scene_split(23)
        self.assertEqual(len(train), 13)
        self.assertEqual(len(val), 5)
        self.assertEqual(len(test), 5)
        np.testing.assert_array_equal(np.sort(np.concatenate((train, val, test))), np.arange(23))
        for a, b in zip((train, val, test), scene_split(23)):
            np.testing.assert_array_equal(a, b)

    def test_color_ambiguity_is_unavoidable(self):
        gray = np.full((1, 4, 4), 0.5)
        a = rgb_from_gray(gray, np.full_like(gray, 0.1), np.zeros_like(gray))
        b = rgb_from_gray(gray, np.full_like(gray, -0.1), np.zeros_like(gray))
        np.testing.assert_allclose(grayscale(a), grayscale(b), atol=1e-14)
        self.assertGreater(float(np.max(np.abs(a - b))), 0.1)
        weights = fit_colorizer(generate_scenes(12), 0.01)
        np.testing.assert_allclose(predict(grayscale(a), weights), predict(grayscale(b), weights))

    def test_prediction_preserves_luminance_on_fixture(self):
        scenes = generate_scenes(12)
        weights = fit_colorizer(scenes[:8], 0.001)
        gray = grayscale(scenes[8:])
        prediction = predict(gray, weights)
        self.assertEqual(prediction.shape, scenes[8:].shape)
        self.assertTrue(np.all((prediction >= 0) & (prediction <= 1)))
        np.testing.assert_allclose(grayscale(prediction), gray, atol=1e-12)

    def test_test_targets_do_not_affect_tuning_or_prediction(self):
        scenes = generate_scenes(20)
        _, _, test = scene_split(20)
        first = benchmark(20)
        changed = scenes.copy()
        # Preserve the held-out input luminance but alter its ground-truth chroma.
        gray = grayscale(scenes[test])
        changed[test] = rgb_from_gray(gray, np.zeros_like(gray), np.zeros_like(gray))
        with patch("research.colorization.generate_scenes", return_value=changed):
            second = benchmark(20)
        self.assertEqual(first[0]["selected_penalty"], second[0]["selected_penalty"])
        self.assertEqual(first[0]["validation_rgb_mae"], second[0]["validation_rgb_mae"])
        np.testing.assert_allclose(first[2], second[2], atol=1e-12)
        self.assertNotEqual(first[0]["test"], second[0]["test"])

    def test_metrics_known_values(self):
        target = np.full((2, 4, 4, 3), 0.5)
        self.assertEqual(evaluate(target, target)["rgb_mae"], 0)
        self.assertIsNone(evaluate(target, target)["psnr_db"])
        score = evaluate(target, target + 0.1)
        self.assertAlmostEqual(score["rgb_rmse"], 0.1)
        self.assertAlmostEqual(score["psnr_db"], 20)
        self.assertAlmostEqual(score["luma_mae"], 0.1)
        self.assertAlmostEqual(score["chroma_rmse"], 0)

    def test_invalid_inputs(self):
        for gray in (np.zeros((4, 4)), np.full((1, 4, 4), np.nan),
                     np.full((1, 4, 4), 1.1)):
            with self.assertRaises(ValueError):
                features(gray)
        with self.assertRaises(ValueError):
            scene_split(3)
        with self.assertRaises(ValueError):
            fit_colorizer(generate_scenes(10), 0)
        with self.assertRaises(ValueError):
            evaluate(np.zeros((1, 4, 4, 3)), np.zeros((2, 4, 4, 3)))

    def test_preview_is_heldout_grid(self):
        _, baseline, prediction, target = benchmark(20)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preview.png"
            save_preview(path, baseline, prediction, target)
            with Image.open(path) as image:
                self.assertEqual(image.size, (384, 512))
                self.assertEqual(image.mode, "RGB")


if __name__ == "__main__":
    unittest.main()
