"""Two shared-axis panels: optical centroid/profile and integrated light.

Reuse video, preprocessing and moments through multishot.analyze_frames.
No synchronization, acquisition times or statistical uncertainties are inferred.
Run python -m vde.position_intensity --help from the project root.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .centroid import DetectionCriterion, optical_vertical
from .multishot import Configuration, Result, Windows, analyze_frames
from .preprocessing import ROI
from .video import read_frames


def _horizontal_axis(count, experimental_times_s=None):
    """Validate supplied centers and derive display edges without resampling.

    Nonuniform external times are supported. Midpoint bin edges describe the
    visualization, not exposure durations or inferred acquisition times.
    """
    if experimental_times_s is None:
        return np.arange(count), np.arange(count+1)-.5, "Índice de fotograma k"
    raw_times = np.asarray(experimental_times_s)
    if raw_times.dtype.kind not in "iuf":
        raise ValueError("External times must be numeric seconds, not dates, strings or booleans")
    times = raw_times.astype(np.float64, copy=False)
    if (times.ndim != 1 or times.size != count or count < 2
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("External times must be finite, strictly increasing, one per frame (at least two)")
    midpoints = times[:-1] + np.diff(times)/2
    edges = np.r_[times[0]-(times[1]-times[0])/2, midpoints,
                  times[-1]+(times[-1]-times[-2])/2]
    if not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("External times do not provide representable increasing display edges")
    return times, edges, "Tiempo experimental suministrado [s]"


def _validate_selection(selected_frame, count):
    if selected_frame is not None and (
        isinstance(selected_frame, bool) or not isinstance(selected_frame, (int, np.integer))
        or not 0 <= selected_frame < count
    ):
        raise ValueError("selected_frame must be an in-range integer index or None")


def plot_position_intensity(frames, result: Result, selected_frame=None, *, title="Video",
                            profile_vmax=None, light_max=None, experimental_times_s=None):
    """Return two data panels sharing x, with an inset color scale.

    Top: z_opt(k) on P(z_opt,k), retaining low-emission results as crosses.
    Bottom: L(k), including every frame, and configured detection threshold.
    External times must already correspond one-to-one to the frames. This
    function never aligns signals, derives times from fps or resamples.
    selected_frame adds a reference marker only; there is no RGB panel.
    """
    _validate_selection(selected_frame, len(frames))
    if result.profiles is None:
        raise ValueError("Profiles are required for the optical background")
    for bound in (profile_vmax, light_max):
        if bound is not None and (not np.isfinite(bound) or bound <= 0):
            raise ValueError("Display bounds must be positive finite values")
    df = result.observables
    if len(df) != len(frames) or not np.array_equal(df.frame_index, np.arange(len(frames))):
        raise ValueError("Observables must match all frames in presentation order")
    height = frames[0].shape[0]
    if result.metadata["image_height"] != height:
        raise ValueError("Original image height mismatch")
    roi = ROI(**result.metadata["configuration"]["roi"])
    if result.profiles.shape != (len(df), roi.y1-roi.y0):
        raise ValueError("Profile dimensions must match frames and ROI")
    cached_times = df["experimental_time_s"].to_numpy() if "experimental_time_s" in df else None
    if experimental_times_s is not None and cached_times is not None:
        supplied = np.asarray(experimental_times_s, dtype=np.float64)
        if not np.array_equal(supplied, cached_times):
            raise ValueError("External plotting times differ from exported observation times")
    times = experimental_times_s if experimental_times_s is not None else cached_times
    x, x_edges, xlabel = _horizontal_axis(len(df), times)
    z_edges = optical_vertical(np.arange(roi.y0, roi.y1+1)-.5, height)
    fig, (pos_ax, light_ax) = plt.subplots(2, 1, sharex=True, figsize=(11,7),
                                          gridspec_kw={"height_ratios": (2.4,1)})
    fig.subplots_adjust(left=.10, right=.85, top=.89, bottom=.10, hspace=.15)
    im = pos_ax.pcolormesh(x_edges, z_edges, result.profiles.T, shading="flat",
                           cmap="magma", vmin=0,
                           vmax=profile_vmax if profile_vmax is not None else max(float(result.profiles.max()),1))
    detected = df.centroid_valid & np.isfinite(df.z_opt_px)
    pos_ax.plot(x, df.z_opt_px.where(detected), "o-", ms=3, lw=1, color="cyan",
                label="Centroide detectable")
    invalid = ~detected & np.isfinite(df.z_opt_px)
    pos_ax.scatter(x[invalid], df.loc[invalid,"z_opt_px"], marker="x", s=17,
                   color="gray", label="No detectable (conservado)")
    pos_ax.set(title="Centroide sobre el perfil óptico integrado", ylabel="z_opt [px, hacia arriba]")
    pos_ax.legend(fontsize=8, loc="lower left")
    # The color scale is a child of the upper panel, not a third data panel.
    color_ax = pos_ax.inset_axes([1.025, 0, .025, 1])
    colorbar = fig.colorbar(im, cax=color_ax)
    colorbar.set_label("P [intensidad digital sumada por fila]", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    light_ax.plot(x, df.L/1e6, color="#145a86", lw=1.5)
    threshold = result.metadata["residual"]["threshold"]
    light_ax.axhline(threshold/1e6, color="gray", ls="--", lw=1, label="Criterio de detección")
    light_ax.set(xlabel=xlabel, ylabel="L [10⁶ u. digitales]", title="Intensidad integrada")
    light_ax.legend(fontsize=8, loc="upper right"); light_ax.grid(alpha=.2)
    if light_max is not None:
        light_ax.set_ylim(0, light_max/1e6)
    for ax in (pos_ax, light_ax):
        if selected_frame is not None:
            ax.axvline(x[selected_frame], color="#30bfa5", ls="--", lw=1)
        for k in result.metadata["windows"]["terminal"]:
            ax.axvspan(x_edges[k], x_edges[k+1], color="cyan", alpha=.08)
    pos_ax.set_ylim(float(z_edges.min()), float(z_edges.max()))
    light_ax.set_xlim(x_edges[0],x_edges[-1])
    suffix = "índice de fotograma" if times is None else "tiempos externos, sin sincronización calculada"
    fig.suptitle(f"{title} | posición óptica e intensidad | {suffix}")
    return fig


def generate_from_video(video, output_dir, windows: Windows, selected_frame=None,
                        config: Configuration = Configuration(), *,
                        detection: DetectionCriterion = DetectionCriterion(),
                        profile_vmax=None, light_max=None, experimental_times_s=None):
    """Export all frame moments, a two-panel figure and provenance JSON.

    Detection changes validity and threshold, never intensities or moments.
    Optional seconds are accepted as already supplied; no synchronization is
    performed. With no vector, only frame indices are used and exported.
    """
    video, output_dir = Path(video), Path(output_dir)
    frames = read_frames(video)
    _validate_selection(selected_frame, len(frames))
    x, _, _ = _horizontal_axis(len(frames), experimental_times_s)
    result = analyze_frames(frames, windows, config, detection=detection)
    axis_metadata = dict(kind="frame_index", synchronization_performed=False)
    if experimental_times_s is not None:
        result.observables["experimental_time_s"] = x
        axis_metadata.update(kind="external_experimental_time", unit="s",
                              source="supplied_by_caller", samples=len(x))
    result.metadata.update(video=str(video), video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                           selected_frame=int(selected_frame) if selected_frame is not None else None,
                           decoded_frames=len(frames), configuration=asdict(config),
                           detection_criterion=asdict(detection), horizontal_axis=axis_metadata,
                           display=dict(profile_vmax=profile_vmax,light_max=light_max),
                           interpretation=dict(
                               methodological_robustness="sensitivity to processing choices, not physical truth",
                               statistical_uncertainty="not estimated; sigma_y is spatial dispersion",
                               physical_limits="optical brightness centroid, not magnetic axis; no inferred time/calibration"))
    # Validate plotting arguments before creating any export files.
    fig = plot_position_intensity(frames, result, selected_frame, title=f"Descarga {video.stem}",
                                  profile_vmax=profile_vmax, light_max=light_max)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv = output_dir / f"{video.stem}_observables.csv"
    export = result.observables.copy()
    if "experimental_time_s" in export:
        # Preserve fine nonuniform timing even with a large absolute offset.
        export["experimental_time_s"] = [format(t,".17g") for t in x]
    export.to_csv(csv, index=False, na_rep="NaN", float_format="%.12g")
    meta = output_dir / f"{video.stem}_metadata.json"
    meta.write_text(json.dumps(result.metadata,indent=2,ensure_ascii=False),encoding="utf-8")
    png = output_dir / f"{video.stem}_position_intensity.png"
    fig.savefig(png,dpi=160)
    plt.close(fig)
    return {"csv":csv,"metadata":meta,"figure":png}


def _indices(text):
    """Parse inclusive ranges and/or explicit comma-separated indices."""
    try:
        selected=[]
        for piece in text.split(","):
            if ":" in piece:
                start,end=map(int,piece.split(":"))
                if start < 0 or end < start: raise ValueError
                selected.extend(range(start,end+1))
            else:
                value=int(piece)
                if value < 0: raise ValueError
                selected.append(value)
        if len(selected) != len(set(selected)): raise ValueError
        return tuple(selected)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use unique nonnegative indices, e.g. 0,1,2 or 30:35,40:50") from exc


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--frame",type=int,help="Optional zero-based marker index")
    parser.add_argument("--initial",type=_indices,required=True,help="Initial dark frame indices/ranges")
    parser.add_argument("--final",type=_indices,required=True,help="Final dark frame indices/ranges")
    parser.add_argument("--terminal",type=_indices,required=True,help="Reviewed terminal indices/ranges")
    parser.add_argument("--roi",nargs=4,type=int,default=[0,36,480,1240],metavar=("X0","Y0","X1","Y1"))
    parser.add_argument("--intensity",choices=("mean","max"),default="mean")
    parser.add_argument("--background",choices=("initial","final"),default="final")
    parser.add_argument("--detection",choices=("dark_max","fixed"),default="dark_max")
    parser.add_argument("--detection-scale",type=float,default=1.,help="Multiplier of maximum dark residual")
    parser.add_argument("--threshold",type=float,help="Fixed L threshold in summed digital units")
    parser.add_argument("--profile-vmax",type=float,help="Common P color maximum across videos")
    parser.add_argument("--light-max",type=float,help="Common L axis maximum in unscaled digital units")
    args=parser.parse_args()
    try:
        detection=DetectionCriterion(args.detection,args.detection_scale,args.threshold)
    except ValueError as exc:
        parser.error(str(exc))
    paths=generate_from_video(args.video,args.output,Windows(args.initial,args.final,args.terminal),
        args.frame,Configuration(ROI(*args.roi),args.intensity,args.background),detection=detection,
        profile_vmax=args.profile_vmax,light_max=args.light_max)
    for kind,path in paths.items():print(f"{kind}: {path}")


if __name__ == "__main__":
    main()
