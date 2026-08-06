# Digital Image Processing Toolkit

A from-scratch educational toolkit covering the major stages of a classical
image-processing pipeline: geometric transformation, enhancement, Fourier
filtering, restoration, compression, morphology, edge detection, and
segmentation.

The project consolidates six UC San Diego CSE 166 programming assignments into
a reusable, tested Python package. Course prompts, personal information,
textbook material, and duplicated notebook environments are intentionally
excluded.

![Toolkit demonstration](results/demo.png)

## Features

| Area | Implementations |
|---|---|
| Geometry | Centered rotation, inverse mapping, nearest-neighbor and bilinear interpolation |
| Enhancement | Piecewise intensity mapping, histogram equalization, Laplacian sharpening, Sobel gradients |
| Frequency domain | Direct 2-D DFT, DFT/IDFT reconstruction, ideal and Gaussian low-pass filters, antialiased subsampling |
| Restoration and color | Adaptive local noise reduction, inverse filtering, RGB/HSI conversion, intensity-only equalization |
| Compression | Orthonormal DCT basis, block DCT coefficient removal, multilevel wavelet compression |
| Morphology and vision | Line extraction, conditional-dilation connected components, non-maximum suppression, k-means segmentation |

## Design Highlights

- Core numerical operations are expressed with NumPy rather than hidden behind
  a single high-level image-processing call.
- The direct DFT and conditional-dilation component labeling are retained as
  readable reference implementations.
- Randomized k-means accepts a seed for reproducible experiments.
- Input validation and edge-case handling were added during the portfolio
  refactor.
- Automated tests verify numerical reconstruction, transforms, components,
  compression, and segmentation.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

Run the tests:

```bash
pytest
```

Generate a visual demonstration:

```bash
python examples/demo.py
```

The output is saved to `results/demo.png`.

## Quick Example

```python
import numpy as np
from skimage import data

from image_processing import gaussian_lowpass, gradient_magnitude

image = data.camera()
smoothed = gaussian_lowpass(image, variance=800)
edges = gradient_magnitude(np.clip(smoothed, 0, 255).astype(np.uint8))
```

## My Contribution

I implemented the image-processing algorithms, conducted and interpreted the
experiments, and produced the original results across six course assignments.
For this portfolio version, I reorganized the implementations into modules,
corrected the Fourier round-trip return value, added validation and deterministic
options, and built automated tests and a standalone demonstration.

The original assignment notebooks and teaching scaffolding were provided by the
course and are not included here.
