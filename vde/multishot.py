"""Reusable per-shot optical observables and one-factor sensitivity analysis."""

from dataclasses import dataclass, asdict
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .preprocessing import ROI, rgb_to_intensity, temporal_background, subtract_background
from .centroid import image_moments, vertical_profile, saturated_fraction, residual_validity, optical_vertical, DetectionCriterion


@dataclass(frozen=True)
class Windows:
    """Manually reviewed, zero-based frame indices, not experimental times."""
    initial: tuple[int, ...]
    final: tuple[int, ...]
    terminal: tuple[int, ...]
    note: str = ""

    def validate(self, count):
        for indices in (self.initial, self.final, self.terminal):
            if (not indices or len(set(indices)) != len(indices)
                    or any(not isinstance(i, int) or not 0 <= i < count for i in indices)):
                raise ValueError("Windows must contain unique in-range integer indices")
        if (set(self.initial) & set(self.final)
                or set(self.terminal) & set(self.initial + self.final)):
            raise ValueError("Dark and terminal windows must not overlap")


@dataclass(frozen=True)
class Configuration:
    roi: ROI = ROI(0, 36, 480, 1240)
    intensity: str = "mean"
    background: str = "final"


CONFIGURATIONS = {
    "main": Configuration(),
    "S1": Configuration(intensity="max"),
    "S2": Configuration(roi=ROI(110, 36, 480, 1240)),
    "S3": Configuration(background="initial"),
}


@dataclass
class Result:
    observables: pd.DataFrame
    profiles: np.ndarray | None
    background: np.ndarray | None
    metadata: dict


def analyze_frames(frames, windows: Windows, config: Configuration = Configuration(), *,
                   detection: DetectionCriterion = DetectionCriterion()) -> Result:
    """Recompute background and detection criterion for each configuration.

    Every original result is retained. Saturation uses original decoded RGB,
    with separate ROI and full-frame denominators. Profiles retain absolute y.
    """
    windows.validate(len(frames))
    if config.background not in ("initial", "final"):
        raise ValueError("Unknown background window")
    cropped = np.stack([config.roi.crop(frame) for frame in frames])
    intensity = rgb_to_intensity(cropped, config.intensity)
    background = temporal_background(intensity, getattr(windows, config.background))
    rows, profiles = [], []
    for k, (rgb, raw_intensity) in enumerate(zip(cropped, intensity)):
        corrected = subtract_background(raw_intensity, background)
        rows.append(dict(frame_index=k, **image_moments(corrected, config.roi)))
        profiles.append(vertical_profile(corrected))
        for region, image in (("roi", rgb), ("full", frames[k])):
            for channel, fraction in zip("RGB", saturated_fraction(image)):
                rows[-1][f"saturated_fraction_{channel}_{region}"] = float(fraction)
    df = pd.DataFrame(rows)
    image_height = frames[0].shape[0]
    df["z_opt_px"] = optical_vertical(df.y_c_px, image_height)
    valid, residual = residual_validity(df.L.to_numpy(), windows.initial + windows.final,
                                        criterion=detection)
    df["centroid_valid"] = valid & np.isfinite(df.y_c_px) & np.isfinite(df.x_c_px)
    df["dark_reference"] = df.frame_index.isin(windows.initial + windows.final)
    df["terminal_window"] = df.frame_index.isin(windows.terminal)
    df["L_validity_threshold"] = residual["threshold"]
    metadata = dict(configuration=asdict(config), windows=asdict(windows), residual=residual,
                    image_height=int(image_height),
                    coordinates="absolute pixel centers; y downwards; z_opt=(H-1)-y upwards; sigma_y unchanged",
                    valid_indices=df.loc[df.centroid_valid, "frame_index"].tolist())
    return Result(df, np.stack(profiles), background, metadata)


def export_result(result: Result, directory: str | Path):
    """Export scalars, complete P(y,k) in long-form CSV, and provenance."""
    if result.profiles is None or result.background is None:
        raise ValueError("Full export requires profiles and background")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    df, profiles = result.observables, result.profiles
    df.to_csv(directory / "observables.csv", index=False, na_rep="NaN", float_format="%.12g")
    roi = result.metadata["configuration"]["roi"]
    y = np.tile(np.arange(roi["y0"], roi["y1"]), len(df))
    pd.DataFrame(dict(frame_index=np.repeat(df.frame_index.to_numpy(), profiles.shape[1]),
                      y_px=y, z_opt_px=optical_vertical(y, result.metadata["image_height"]),
                      P=profiles.ravel())).to_csv(directory / "vertical_profiles.csv", index=False,
                                                  float_format="%.12g")
    np.save(directory / "background.npy", result.background, allow_pickle=False)
    (directory / "metadata.json").write_text(json.dumps(result.metadata, indent=2), encoding="utf-8")


def load_observables(directory: str | Path) -> Result:
    """Load cached scalar observables and provenance, without decoding videos.

    Image arrays are intentionally absent; this result supports sensitivity
    comparisons and trajectory plots, not full image/profile export.
    """
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    df = pd.read_csv(directory / "observables.csv")
    if df.frame_index.duplicated().any() or not df.frame_index.is_monotonic_increasing:
        raise ValueError("Cached frame indices must be unique and increasing")
    expected = optical_vertical(df.y_c_px, metadata["image_height"])
    if "z_opt_px" in df:
        if not np.allclose(df.z_opt_px, expected, atol=1e-8, rtol=0, equal_nan=True):
            raise ValueError("Cached z_opt does not match original image coordinates")
    else:
        df["z_opt_px"] = expected
    return Result(df, None, None, metadata)


def load_sensitivity_inputs(directory: str | Path, shot: int) -> dict[str, Result]:
    """Check cached configurations and common provenance against approved inputs."""
    results = {name: load_observables(Path(directory) / str(shot) / name)
               for name in CONFIGURATIONS}
    main = results["main"].metadata
    for name, result in results.items():
        meta = result.metadata
        if meta["configuration"] != asdict(CONFIGURATIONS[name]):
            raise ValueError(f"Cached configuration differs from approved {name}")
        for key in ("windows", "image_height", "video_sha256", "shot"):
            if meta[key] != main[key]:
                raise ValueError(f"Cached provenance mismatch: {name}, {key}")
        if meta["shot"] != shot or meta["method"] != name:
            raise ValueError("Cached shot/method mismatch")
    return results


def sensitivity(reference: Result, alternative: Result) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Signed differences alternative-main, plus metrics on pairwise detection.

    main is a methodological reference, never physical truth. Global and terminal
    metrics use the intersection of both methods' detectable, finite centroids.
    Direction is the sign of end-minus-start coordinate on the same common endpoints;
    it is a net image displacement, not monotonicity or a velocity.
    """
    a = reference.observables.set_index("frame_index")
    b = alternative.observables.set_index("frame_index")
    if not a.index.equals(b.index):
        raise ValueError("Frame indices must match")
    if not a.terminal_window.equals(b.terminal_window):
        raise ValueError("Terminal windows must match")
    common = a.centroid_valid & b.centroid_valid
    diff = pd.DataFrame(dict(frame_index=a.index, common_detectable=common.to_numpy(),
                             terminal_window=a.terminal_window.to_numpy()))
    for coord in ("x_c_px", "y_c_px", "z_opt_px"):
        common &= np.isfinite(a[coord]) & np.isfinite(b[coord])
        diff[f"delta_{coord}"] = (b[coord] - a[coord]).to_numpy()
    diff["common_detectable"] = common.to_numpy()
    rows = []
    for scope, mask in (("all", common), ("terminal", common & a.terminal_window)):
        indices = a.index[mask]
        for coord in ("x_c_px", "y_c_px", "z_opt_px"):
            values = (b.loc[mask, coord] - a.loc[mask, coord]).to_numpy()
            row = dict(scope=scope, coordinate=coord, n=len(values),
                       indices=json.dumps(indices.tolist()),
                       MAE=float(np.abs(values).mean()) if len(values) else np.nan,
                       RMSE=float(np.sqrt(np.mean(values**2))) if len(values) else np.nan,
                       max_abs=float(np.abs(values).max()) if len(values) else np.nan,
                       mean_bias=float(values.mean()) if len(values) else np.nan)
            if len(indices) >= 2:
                start, end = int(indices[0]), int(indices[-1])
                da = float(a.loc[end, coord] - a.loc[start, coord])
                db = float(b.loc[end, coord] - b.loc[start, coord])
                row.update(start_index=start, end_index=end, main_net_change_px=da,
                           alternative_net_change_px=db,
                           direction_preserved=bool(np.sign(da) == np.sign(db)))
            rows.append(row)
    return diff, pd.DataFrame(rows)


def summarize_sensitivity(results: dict[str, Result]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Vertical metrics plus terminal displacement on endpoints common to all methods.

    MAE/RMSE/max/bias use pairwise detection for each interval. Separate terminal_*
    columns use the same first/last terminal frames across all configurations,
    even for rows summarizing the full detectable interval. Missing endpoint
    pairs remain undefined rather than implying direction agreement.
    """
    main = results["main"].observables.set_index("frame_index")
    common = main.terminal_window.copy()
    for result in results.values():
        frame = result.observables.set_index("frame_index")
        if not frame.index.equals(main.index):
            raise ValueError("Frame indices must match")
        common &= frame.centroid_valid & np.isfinite(frame.z_opt_px)
    indices = main.index[common]
    differences, tables = {}, []
    for name, alternative in results.items():
        if name == "main":
            continue
        diff, metrics = sensitivity(results["main"], alternative)
        differences[name] = diff
        table = metrics.loc[metrics.coordinate == "z_opt_px"].copy()
        table["configuration"] = name
        table["terminal_common_indices"] = json.dumps(indices.tolist())
        table["terminal_start_index"] = np.nan
        table["terminal_end_index"] = np.nan
        table["terminal_main_net_change_px"] = np.nan
        table["terminal_alternative_net_change_px"] = np.nan
        table["terminal_direction_preserved"] = pd.Series(pd.NA, index=table.index, dtype="boolean")
        if len(indices) >= 2:
            start, end = int(indices[0]), int(indices[-1])
            alt = alternative.observables.set_index("frame_index")
            da = float(main.loc[end, "z_opt_px"] - main.loc[start, "z_opt_px"])
            db = float(alt.loc[end, "z_opt_px"] - alt.loc[start, "z_opt_px"])
            table["terminal_start_index"] = start
            table["terminal_end_index"] = end
            table["terminal_main_net_change_px"] = da
            table["terminal_alternative_net_change_px"] = db
            table["terminal_direction_preserved"] = np.sign(da) == np.sign(db)
        tables.append(table)
    return differences, pd.concat(tables, ignore_index=True)
