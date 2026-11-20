"""Intensity-weighted image moments in absolute pixel coordinates.

These observables describe light in an image, not a magnetic axis. No spatial
threshold, acquisition timing, or per-frame normalization is introduced here.
"""

from dataclasses import asdict, dataclass

import numpy as np

from .preprocessing import ROI


def optical_vertical(y, image_height: int) -> np.ndarray:
    """z_opt = (H - 1) - y, using original image height, never ROI height.

    Coordinates are optical pixels increasing upwards, not calibrated physical
    coordinates. NaNs remain NaN; this does not alter a spatial dispersion.
    """
    if (isinstance(image_height, bool) or not isinstance(image_height, (int, np.integer))
            or image_height < 1):
        raise ValueError("image_height must be a positive integer")
    return (image_height - 1) - np.asarray(y, dtype=np.float64)


def _image(intensity: np.ndarray) -> np.ndarray:
    values = np.asarray(intensity, dtype=np.float64)
    if (values.ndim != 2 or not values.size or not np.isfinite(values).all()
            or np.any(values < 0)):
        raise ValueError("Expected a nonempty, finite, nonnegative H x W image")
    return values


def vertical_profile(intensity: np.ndarray) -> np.ndarray:
    """Return P(y) = sum_x I(y,x), accumulating in float64."""
    return _image(intensity).sum(axis=1)


def image_moments(intensity: np.ndarray, roi: ROI) -> dict[str, float]:
    """L, x_c, y_c and population sigma_y for an already cropped intensity image.

    Integer pixel indices locate pixel centers. sigma_y measures emission
    spread, not uncertainty of the centroid. At L=0 both centroids and sigma_y
    are NaN. The input intensity and original results are never modified.
    """
    values = _image(intensity)
    if (roi.x0 < 0 or roi.y0 < 0 or
            values.shape != (roi.y1 - roi.y0, roi.x1 - roi.x0)):
        raise ValueError("Intensity dimensions must match a nonnegative ROI")
    # Reuse the ROI coordinate validation with a virtual image, without allocating.
    roi.crop(np.broadcast_to(0, (roi.y1, roi.x1)))
    profile = values.sum(axis=1)
    total = float(profile.sum())
    if total == 0:
        return dict(L=0.0, x_c_px=float("nan"), y_c_px=float("nan"),
                    sigma_y_px=float("nan"))
    x = np.arange(roi.x0, roi.x1, dtype=np.float64)
    y = np.arange(roi.y0, roi.y1, dtype=np.float64)
    x_c = float(np.dot(values.sum(axis=0), x) / total)
    y_c = float(np.dot(profile, y) / total)
    sigma_y = float(np.sqrt(np.dot(profile, (y - y_c)**2) / total))
    return dict(L=total, x_c_px=x_c, y_c_px=y_c, sigma_y_px=sigma_y)


def saturated_fraction(rgb: np.ndarray) -> np.ndarray:
    """Per-channel fraction at code 255 in decoded original RGB uint8 pixels.

    Apply to the original RGB crop, before intensity conversion/subtraction.
    This detects decoded-channel clipping; it cannot establish sensor saturation.
    The denominator is the number of spatial pixels, separately for R, G, B.
    """
    values = np.asarray(rgb)
    if values.ndim != 3 or values.shape[-1] != 3 or not values.size or values.dtype != np.uint8:
        raise ValueError("Expected a nonempty H x W x 3 RGB uint8 image")
    return np.mean(values == 255, axis=(0, 1), dtype=np.float64)


@dataclass(frozen=True)
class DetectionCriterion:
    """Integrated-light detection, independent of any spatial intensity cutoff.

    dark_max: L > scale * max(L_dark), default scale=1 reproduces stages C-E.
    fixed: L > threshold, in summed digital intensity units, with scale=1.
    Neither rule represents a statistical confidence level.
    """

    method: str = "dark_max"
    scale: float = 1.0
    threshold: float | None = None

    def __post_init__(self):
        if self.method not in ("dark_max", "fixed"):
            raise ValueError("Detection method must be dark_max or fixed")
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Detection scale must be finite and positive")
        if self.method == "dark_max" and self.threshold is not None:
            raise ValueError("A fixed threshold cannot accompany dark_max")
        if self.method == "fixed":
            if self.threshold is None or not np.isfinite(self.threshold) or self.threshold < 0:
                raise ValueError("fixed detection requires a finite nonnegative threshold")
            if self.scale != 1:
                raise ValueError("Detection scale only applies to dark_max")


def residual_validity(integrated_light: np.ndarray, dark_indices, *,
                      criterion: DetectionCriterion = DetectionCriterion()) -> tuple[np.ndarray, dict]:
    """Flag integrated light using the requested rule, preserving every result.

    This is an exploratory detection criterion, not a confidence interval or
    independent validation (dark frames may also estimate the background).
    No observable is removed or overwritten. Equality and L=0 are invalid.
    """
    light = np.asarray(integrated_light, dtype=np.float64)
    indices = np.asarray(list(dark_indices))
    if light.ndim != 1 or not light.size or not np.isfinite(light).all() or np.any(light < 0):
        raise ValueError("Expected finite nonnegative integrated intensities")
    if (indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu"
            or indices.min() < 0 or indices.max() >= light.size):
        raise ValueError("Invalid dark-reference indices")
    dark = light[indices]
    threshold = (float(dark.max()) * criterion.scale if criterion.method == "dark_max"
                 else float(criterion.threshold))
    rule = ("L > max(L_dark); no spatial threshold" if criterion.scale == 1 else
            "L > scale * max(L_dark); no spatial threshold") if criterion.method == "dark_max" else (
                "L > fixed threshold; no spatial threshold")
    stats = dict(dark_indices=indices.tolist(), count=int(dark.size),
                 median=float(np.median(dark)), mean=float(dark.mean()),
                 std=float(dark.std()), maximum=float(dark.max()), threshold=threshold,
                 rule=rule, criterion=asdict(criterion))
    return (light > threshold) & (light > 0), stats
