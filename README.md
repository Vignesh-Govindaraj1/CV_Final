# Grayscale image colorization

The original [notebook](Cv_Final.ipynb) contains a TensorFlow convolutional
autoencoder for grayscale-to-RGB colorization at 120 × 120 pixels. It is
preserved, including its recorded training output. The original source
dataset is not included; its provenance, redistribution rights and individual
contribution details are not established here. The original notebook uses an
unseeded random split and its test subset for training-time validation;
historical results are not independently reproduced.

## Reproducible colorization benchmark

An independent, AI-assisted extension demonstrates the evaluation protocol on
small, synthetic scenes. It is not a reproduction of the TensorFlow model.
It compares a grayscale copy baseline with a CPU-friendly local ridge
colorizer, using intensity, vertical position and neighborhood means to
predict red and blue chroma residuals. Green is derived to preserve input
luminance before clipping.

Each generated 32 × 32 landscape contains randomized horizons, intensity
noise and circular objects with independently sampled hues. All images are
generated in code: no external assets, real photos or personal data.
The default split is 108 training, 36 validation and 36 test **scenes** (not
pixels); regularization is selected on validation scenes only. The final
test subset is evaluated once per run.

### Run locally

Requires Python 3.12:

```bash
python -m venv .venv
# Activate the virtual environment before installing.
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests -v
python -m research.colorization --output output
```

The CLI writes `output/metrics.json` and `output/preview.png`. Each preview
row shows grayscale input, predicted RGB and synthetic RGB target.

### Default experiment

Seed 41; split seed 19; 180 generated scenes. Measured locally using the
pinned dependencies. RGB errors are normalized to [0, 1]; PSNR assumes
unit peak intensity.

| Method | RGB MAE | RGB RMSE | PSNR (dB) | Scene MAE p90 |
| --- | ---: | ---: | ---: | ---: |
| Grayscale copy | 0.06311 | 0.08281 | 21.64 | 0.06868 |
| Local ridge | 0.02698 | 0.04391 | 27.15 | 0.03319 |

The model benefits from intentionally simple spatial and palette priors;
these numbers cannot be generalized to natural photographs or compared
against the original notebook's loss. Many colors share the same grayscale
intensity, so the exact original hue is inherently unknowable. Tests include
an explicit equal-luminance/different-color example, scene split isolation,
test-target independence, metric checks and preview generation. Tiny
floating-point differences across platforms are possible.

Further work requires confirming the original dataset and contribution
rights before reproduction, establishing a separate validation/test split
and comparing a learned convolutional model on authorized data.
