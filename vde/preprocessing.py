"""Pixel-space optical preprocessing; no acquisition times or physical axes."""

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class ROI:
    """Zero-based pixel bounds: [x0, x1) columns, [y0, y1) rows."""

    x0: int
    y0: int
    x1: int
    y1: int

    def crop(self, image: np.ndarray) -> np.ndarray:
        """Crop an H×W image or H×W×C image without resampling."""
        if image.ndim not in (2, 3):
            raise ValueError("Expected an H×W or H×W×C image")
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer))
               for v in (self.x0, self.y0, self.x1, self.y1)):
            raise ValueError("ROI bounds must be integer pixel coordinates")
        h, w = image.shape[:2]
        if not (0 <= self.x0 < self.x1 <= w and 0 <= self.y0 < self.y1 <= h):
            raise ValueError("ROI must be nonempty and inside the image")
        return image[self.y0:self.y1, self.x0:self.x1, ...]


def rgb_to_intensity(rgb: np.ndarray, method: Literal["mean", "max"] = "mean") -> np.ndarray:
    """Convert RGB images/stacks to float32 before reducing channels.

    Values retain the input digital scale; neither method is a radiometric
    calibration or a per-frame normalization.
    """
    if rgb.ndim < 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected RGB data with three channels on the last axis")
    values = np.asarray(rgb, dtype=np.float32)
    if method == "mean":
        return values.mean(axis=-1)
    if method == "max":
        return values.max(axis=-1)
    raise ValueError("method must be 'mean' or 'max'")


def temporal_background(intensities: np.ndarray, indices) -> np.ndarray:
    """Temporal median of selected intensity frames (N×H×W).

    Convert RGB to the desired intensity definition *before* taking the median;
    a median and a channel reduction do not generally commute.
    """
    values = np.asarray(intensities, dtype=np.float32)
    selected = np.asarray(list(indices))
    if values.ndim != 3 or len(values) == 0:
        raise ValueError("Expected a nonempty N×H×W intensity stack")
    if selected.ndim != 1 or selected.size == 0 or selected.dtype.kind not in "iu":
        raise ValueError("indices must be a nonempty sequence of integers")
    if selected.min() < 0 or selected.max() >= len(values):
        raise ValueError("Background indices outside stack")
    return np.median(values[selected], axis=0).astype(np.float32, copy=False)


def subtract_background(intensities: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Subtract in float32 and clip negative differences to zero."""
    values = np.asarray(intensities, dtype=np.float32)
    bg = np.asarray(background, dtype=np.float32)
    if values.ndim not in (2, 3) or bg.ndim != 2 or values.shape[-2:] != bg.shape:
        raise ValueError("Background must match intensity image spatial dimensions")
    return np.maximum(values - bg, 0)
