"""Offset-only optical/photodiode alignment with annotation-confirmed 0.1 ms spacing.

Optical algorithms and historical signal readers are not modified. The legacy
visible_emission channel is used as the requested H-alpha reference, with its
spectral identification explicitly qualified in metadata.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.integrate import cumulative_trapezoid

from .centroid import optical_vertical
from .multishot import Result, load_observables


FRAME_INTERVAL_MS = 0.1  # Confirmed in original image annotations; NEVER fitted.


@dataclass
class ReferenceSignal:
    time_ms: np.ndarray
    signal_v: np.ndarray
    metadata: dict

    def __post_init__(self):
        self.time_ms = np.asarray(self.time_ms, dtype=np.float64)
        self.signal_v = np.asarray(self.signal_v, dtype=np.float64)
        if (self.time_ms.ndim != 1 or self.signal_v.shape != self.time_ms.shape
                or self.time_ms.size < 3 or not np.isfinite(self.time_ms).all()
                or not np.isfinite(self.signal_v).all() or np.any(np.diff(self.time_ms) <= 0)):
            raise ValueError("Reference must have finite values and increasing times in ms")


def load_halpha(shot: int, data_directory) -> ReferenceSignal:
    """Call procesamiento_senales.get_emission and restore its temporary path.

    The historical routine returns abs(visible_emission/data) and milliseconds.
    HDF5 attributes are checked rather than assuming a time conversion. No
    change is written to the historical module or the experimental data.
    """
    from scripts import procesamiento_senales as ps

    directory = Path(data_directory).resolve()
    path = directory / f"{shot}MD.nxs"
    with h5py.File(path,"r") as file:
        group = file["spectroscopy/visible_emission"]
        time_units = group["time"].attrs.get("units","")
        signal_units = group["data"].attrs.get("units","")
    if isinstance(time_units,bytes): time_units = time_units.decode()
    if isinstance(signal_units,bytes): signal_units = signal_units.decode()
    if time_units != "ms" or signal_units != "V":
        raise ValueError("Expected time in ms and photodiode signal in V")
    previous_path = ps.ruta
    try:
        ps.ruta = str(directory) + os.sep
        time, signal = ps.get_emission(shot)
    finally:
        ps.ruta = previous_path
    metadata = dict(shot=int(shot),source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        reader="scripts.procesamiento_senales.get_emission",
        reader_sha256=hashlib.sha256(Path(ps.__file__).read_bytes()).hexdigest(),
        dataset="spectroscopy/visible_emission",time_units="ms",signal_units="V",
        historical_transform="absolute value, as returned by get_emission",
        spectral_identification="Requested H-alpha reference; metadata only identifies a visible photodiode, not a 656.3 nm filter")
    return ReferenceSignal(time,signal,metadata)


class ReferenceAverager:
    """Fixed centered 0.1 ms averaging for waveform comparison, not exposure inference."""

    def __init__(self, reference: ReferenceSignal):
        self.reference = reference
        self.integral = cumulative_trapezoid(reference.signal_v,reference.time_ms,initial=0)

    def sample(self, centers_ms):
        centers = np.asarray(centers_ms,dtype=np.float64)
        half = FRAME_INTERVAL_MS/2
        time = self.reference.time_ms
        if (not np.isfinite(centers).all() or np.any(centers-half < time[0]-1e-10)
                or np.any(centers+half > time[-1]+1e-10)):
            raise ValueError("Full reference averaging windows must be inside recorded support")
        high = np.interp((centers+half).ravel(),time,self.integral)
        low = np.interp((centers-half).ravel(),time,self.integral)
        return ((high-low)/FRAME_INTERVAL_MS).reshape(centers.shape)


def normalize_curve(values):
    """Global min/max scale for an entire comparison curve, never per image."""
    values = np.asarray(values,dtype=np.float64)
    span = np.ptp(values)
    if not np.isfinite(values).all() or span <= 0:
        raise ValueError("Comparison curves must be finite and nonconstant")
    return (values-values.min())/span


def _correlation(a,b):
    a,b = np.asarray(a)-np.mean(a),np.asarray(b)-np.mean(b)
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(np.dot(a,b)/denominator,-1,1)) if denominator > 0 else None


def fit_offset(integrated_light, reference: ReferenceSignal, *,
               search_bounds_ms=None, offset_step_ms=0.001):
    """Fit t0 only: maximize Pearson r over all frames with complete reference support.

    Time spacing and averaging width are fixed at 0.1 ms, not optimized. A
    centered reference average limits fast waveform structure before comparison
    with 10 kHz optical samples; it is not a known camera exposure response.
    Lag-profile widths below are descriptive diagnostics, not confidence limits.
    """
    light = np.asarray(integrated_light,dtype=np.float64)
    if light.ndim != 1 or light.size < 3 or not np.isfinite(light).all() or np.any(light < 0):
        raise ValueError("Need a finite nonnegative integrated-light sequence")
    optical_normalized = normalize_curve(light)
    if not np.isfinite(offset_step_ms) or offset_step_ms <= 0:
        raise ValueError("offset_step_ms must be finite and positive")
    relative = np.arange(light.size)*FRAME_INTERVAL_MS
    lower = reference.time_ms[0]+FRAME_INTERVAL_MS/2
    upper = reference.time_ms[-1]-relative[-1]-FRAME_INTERVAL_MS/2
    if search_bounds_ms is not None:
        lo,hi = map(float,search_bounds_ms)
        if not np.isfinite([lo,hi]).all() or lo < lower-1e-10 or hi > upper+1e-10:
            raise ValueError("Search bounds must preserve complete reference support")
        lower,upper = lo,hi
    if upper <= lower:
        raise ValueError("Reference/search interval too short for complete optical sequence")
    count = int(np.floor((upper-lower)/offset_step_ms))+1
    if not 2 <= count <= 200001:
        raise ValueError("Use a search grid with 2 to 200001 offsets")
    shifts = lower+np.arange(count)*offset_step_ms
    averaging = ReferenceAverager(reference)
    samples = averaging.sample(shifts[:,None]+relative[None,:])
    optical_centered = light-light.mean()
    reference_centered = samples-samples.mean(axis=1,keepdims=True)
    reference_norm = np.linalg.norm(reference_centered,axis=1)
    denominators = reference_norm*np.linalg.norm(optical_centered)
    numerical_floor = (100*np.finfo(float).eps*np.maximum(1,np.max(np.abs(samples),axis=1))
                       *np.sqrt(light.size))
    correlation = np.full(count,np.nan)
    np.divide(reference_centered@optical_centered,denominators,
              out=correlation,where=(denominators>0)&(reference_norm>numerical_floor))
    correlation = np.clip(correlation,-1,1)
    if not np.isfinite(correlation).any():
        raise ValueError("No varying reference waveform on the search interval")
    best = int(np.nanargmax(correlation))
    if correlation[best] <= 0:
        raise ValueError("No positively correlated alignment found")
    t0 = float(shifts[best])
    matched = samples[best]
    reference_normalized = normalize_curve(matched)
    error = optical_normalized-reference_normalized
    threshold = correlation[best]-.01
    left = right = best
    while left>0 and correlation[left-1]>=threshold: left-=1
    while right<count-1 and correlation[right+1]>=threshold: right+=1
    outside = np.abs(shifts-t0) >= FRAME_INTERVAL_MS
    competitor = float(np.nanmax(correlation[outside])) if np.isfinite(correlation[outside]).any() else None
    metrics = dict(t0_ms=t0,frame_interval_ms=FRAME_INTERVAL_MS,frame_interval_fitted=False,
        annotation_frequency_hz=1000/FRAME_INTERVAL_MS,n_frames=int(light.size),
        fit_method="global maximum of Pearson r; offset only; all optical frames retained",
        reference_average_width_ms=FRAME_INTERVAL_MS,
        reference_average_is_known_exposure=False,offset_grid_step_ms=float(offset_step_ms),
        search_min_ms=float(shifts[0]),search_max_ms=float(shifts[-1]),
        pearson_r=float(correlation[best]),normalized_rmse=float(np.sqrt(np.mean(error**2))),
        normalized_mae=float(np.mean(np.abs(error))),normalized_bias_optical_minus_reference=float(error.mean()),
        normalization="separate global min/max over the 51 matched samples; display/comparison only",
        lag_r_drop_0p01_min_ms=float(shifts[left]),lag_r_drop_0p01_max_ms=float(shifts[right]),
        lag_r_drop_0p01_is_confidence_interval=False,
        best_r_outside_0p1ms=competitor,
        best_is_search_boundary=bool(best==0 or best==count-1),
        optical_peak_time_ms=float(t0+relative[np.argmax(light)]),
        reference_averaged_peak_time_ms=float(t0+relative[np.argmax(matched)]),
        peak_time_difference_ms=float(relative[np.argmax(light)]-relative[np.argmax(matched)]),
        interpretation="shape-based alignment, not independently validated trigger timing")
    scan = pd.DataFrame(dict(t0_ms=shifts,pearson_r=correlation))
    return metrics,scan,matched,optical_normalized,reference_normalized


def load_cached_optical(directory) -> Result:
    """Load validated moments and P from existing exports without recomputing optics."""
    directory = Path(directory)
    result = load_observables(directory)
    df = result.observables
    if not np.array_equal(df.frame_index,np.arange(len(df))):
        raise ValueError("Need every original frame in consecutive presentation order")
    if result.metadata["method"] != "main":
        raise ValueError("Use approved main optical observables for synchronization")
    profile = pd.read_csv(directory/"vertical_profiles.csv")
    grid = profile.pivot(index="frame_index",columns="y_px",values="P")
    roi = result.metadata["configuration"]["roi"]
    if (not np.array_equal(grid.index,df.frame_index)
            or not np.array_equal(grid.columns,np.arange(roi["y0"],roi["y1"]))
            or not np.isfinite(grid.to_numpy()).all()):
        raise ValueError("Cached profiles must cover all frames and ROI rows")
    result.profiles = grid.to_numpy()
    return result


def synchronize_optical(result: Result, reference: ReferenceSignal, **fit_options):
    """Copy optical observables, adding fixed-spacing experimental times and diagnostics."""
    metrics,scan,matched,ln,hn = fit_offset(result.observables.L,reference,**fit_options)
    df = result.observables.copy()
    if not np.array_equal(df.frame_index,np.arange(len(df))):
        raise ValueError("Every original frame must be present")
    df["frame_relative_time_ms"] = df.frame_index*FRAME_INTERVAL_MS
    df["t0_ms"] = metrics["t0_ms"]
    df["frame_interval_ms"] = FRAME_INTERVAL_MS
    df["t_exp_ms"] = metrics["t0_ms"]+df.frame_relative_time_ms
    df["experimental_time_s"] = df.t_exp_ms/1000
    df["halpha_at_center_V"] = np.interp(df.t_exp_ms,reference.time_ms,reference.signal_v)
    df["halpha_mean_0p1ms_V"] = matched
    df["optical_curve_normalized"] = ln
    df["halpha_curve_normalized"] = hn
    df["sync_pearson_r"] = metrics["pearson_r"]
    df["sync_normalized_rmse"] = metrics["normalized_rmse"]
    detectable = df.centroid_valid.to_numpy()
    metrics["n_detectable_frames"] = int(detectable.sum())
    metrics["pearson_r_detectable_only"] = _correlation(df.L[detectable],matched[detectable]) if detectable.sum()>=3 else None
    metrics["normalized_rmse_detectable_only"] = float(np.sqrt(np.mean((ln[detectable]-hn[detectable])**2))) if detectable.any() else None
    metadata = dict(optical=result.metadata,reference=reference.metadata,synchronization=metrics,
        absolute_time_reference="same time origin as the recorded photodiode signal",
        annotation_evidence="0, 100 us, ..., 1.0 ms at k=10, ..., 5.0 ms at k=50; denominator 5.1 ms",
        original_optical_moments_preserved=True)
    return df,metrics,scan,metadata


def plot_synchronized(result: Result, df, reference: ReferenceSignal, metrics, *, shot=None,
                       profile_vmax=75000,light_max=60000000):
    """Three vertically aligned data panels sharing experimental milliseconds."""
    if result.profiles is None: raise ValueError("Need cached optical profiles")
    t = df.t_exp_ms.to_numpy()
    edges = metrics["t0_ms"]+(np.arange(len(df)+1)-.5)*FRAME_INTERVAL_MS
    roi = result.metadata["configuration"]["roi"]
    z_edges = optical_vertical(np.arange(roi["y0"],roi["y1"]+1)-.5,result.metadata["image_height"])
    fig,axes = plt.subplots(3,1,sharex=True,figsize=(11,9),gridspec_kw={"height_ratios":(2.2,1,1)})
    fig.subplots_adjust(left=.10,right=.85,top=.90,bottom=.08,hspace=.20)
    im = axes[0].pcolormesh(edges,z_edges,result.profiles.T,shading="flat",cmap="magma",vmin=0,vmax=profile_vmax)
    detected = df.centroid_valid & np.isfinite(df.z_opt_px)
    axes[0].plot(t,df.z_opt_px.where(detected),"o-",ms=3,lw=1,color="cyan",label="Centroide detectable")
    invalid = ~detected & np.isfinite(df.z_opt_px)
    axes[0].scatter(t[invalid],df.loc[invalid,"z_opt_px"],color="gray",marker="x",s=17,label="No detectable, conservado")
    axes[0].set(ylabel="z_opt [px]",title="Centroide óptico sobre el fondo de emisión")
    axes[0].legend(fontsize=7,loc="lower left")
    cax = axes[0].inset_axes([1.025,0,.025,1])
    fig.colorbar(im,cax=cax,label="P [intensidad digital sumada por fila]")
    axes[1].plot(t,df.L/1e6,color="#145a86",lw=1.5)
    axes[1].axhline(result.metadata["residual"]["threshold"]/1e6,color="gray",ls="--",lw=.8)
    axes[1].set(ylabel="L [10⁶ u. digitales]",title="Intensidad luminosa integrada",ylim=(0,light_max/1e6))
    mask = (reference.time_ms>=edges[0]) & (reference.time_ms<=edges[-1])
    axes[2].plot(reference.time_ms[mask],reference.signal_v[mask],color="#dbb58c",lw=.35,alpha=.6,label="Fotodiodo original")
    axes[2].plot(t,df.halpha_mean_0p1ms_V,"o-",ms=3,color="#a65016",label="Media centrada 0,1 ms")
    axes[2].set(ylabel="Fotodiodo [V]",xlabel="Tiempo experimental [ms]",
                title="H-alpha solicitada / canal histórico visible_emission")
    axes[2].legend(fontsize=7,loc="upper right")
    for ax in axes:
        ax.set_xlim(edges[0],edges[-1]);ax.grid(alpha=.12)
        for k in result.metadata["windows"]["terminal"]:
            ax.axvspan(edges[k],edges[k+1],color="cyan",alpha=.06)
    fig.suptitle(f"Descarga {shot} | Δt=0,1 ms fijo | t0={metrics['t0_ms']:.3f} ms | r={metrics['pearson_r']:.3f}")
    return fig


def plot_normalized_comparison(df,metrics,*,shot=None):
    fig,ax = plt.subplots(figsize=(11,4.5),layout="constrained")
    ax.plot(df.t_exp_ms,df.optical_curve_normalized,"o-",ms=3,label="L óptica normalizada")
    ax.plot(df.t_exp_ms,df.halpha_curve_normalized,"s-",ms=3,label="Fotodiodo medio 0,1 ms normalizado")
    ax.set(xlabel="Tiempo experimental [ms]",ylabel="Intensidad normalizada globalmente",
           title=f"{shot} | t0={metrics['t0_ms']:.3f} ms | r={metrics['pearson_r']:.3f} | RMSE={metrics['normalized_rmse']:.3f}")
    ax.legend();ax.grid(alpha=.2)
    return fig


def annotation_contact_sheet(frames,shot):
    """Enlarge original lower annotations for manual inspection of every frame.

    Only inspection images are cropped/enlarged; optical processing is untouched.
    This function does not claim OCR or automatically confirm experimental units.
    """
    columns,cell_width,cell_height = 4,470,110
    sheet = Image.new("RGB",(columns*cell_width,((len(frames)+columns-1)//columns)*cell_height),"#ececec")
    draw = ImageDraw.Draw(sheet)
    for k,frame in enumerate(frames):
        x,y = k%columns*cell_width,k//columns*cell_height
        draw.text((x+5,y+3),f"{shot} | frame {k}",fill="black")
        crop = Image.fromarray(frame).crop((0,1240,150,1268)).resize((450,84))
        sheet.paste(crop,(x+5,y+23))
    return sheet


def run_synchronization(shot, optical_directory, data_directory, output_directory,
                         annotation_verification, *, video_directory=None, **fit_options):
    """Use approved cached optical results; export alignment and figures per shot.

    A visually confirmed, video-specific annotation record is mandatory before
    assigning experimental spacing. This guard does not perform OCR. Results
    are written separately; every original moment/validity flag is preserved.
    video_directory allows videos and NXS files to live in separate folders;
    when omitted, both are read from data_directory for compatibility.
    """
    optical_directory,data_directory = Path(optical_directory),Path(data_directory)
    output_directory = Path(output_directory)
    result = load_cached_optical(optical_directory)
    video_directory = Path(video_directory) if video_directory is not None else data_directory
    video = video_directory/f"{shot}.webm"
    video_hash = hashlib.sha256(video.read_bytes()).hexdigest()
    if (annotation_verification.get("shot") != shot
            or annotation_verification.get("confirmed") is not True
            or annotation_verification.get("frame_interval_ms") != FRAME_INTERVAL_MS
            or annotation_verification.get("checked_frame_count") != len(result.observables)
            or annotation_verification.get("video_sha256") != video_hash
            or result.metadata["video_sha256"] != video_hash):
        raise ValueError("Need matching, visually confirmed 0.1 ms annotations for this video")
    sources = {str(optical_directory/name):hashlib.sha256((optical_directory/name).read_bytes()).hexdigest()
               for name in ("observables.csv","vertical_profiles.csv","metadata.json")}
    reference = load_halpha(shot,data_directory)
    df,metrics,scan,metadata = synchronize_optical(result,reference,**fit_options)
    metrics.update(shot=int(shot),annotation_interval_confirmed=True)
    metadata.update(annotation_verification=annotation_verification,optical_source_sha256=sources)
    output_directory.mkdir(parents=True,exist_ok=True)
    df.to_csv(output_directory/"observables_synchronized.csv",index=False,na_rep="NaN",float_format="%.12g")
    scan.to_csv(output_directory/"offset_scan.csv",index=False,na_rep="NaN",float_format="%.12g")
    pd.DataFrame([metrics]).to_csv(output_directory/"synchronization_metrics.csv",index=False,float_format="%.12g")
    (output_directory/"synchronization_metadata.json").write_text(
        json.dumps(metadata,indent=2,ensure_ascii=False),encoding="utf-8")
    fig = plot_synchronized(result,df,reference,metrics,shot=shot)
    fig.savefig(output_directory/"centroid_light_halpha.png",dpi=140);plt.close(fig)
    fig = plot_normalized_comparison(df,metrics,shot=shot)
    fig.savefig(output_directory/"normalized_comparison.png",dpi=140);plt.close(fig)
    fig,ax = plt.subplots(figsize=(10,4),layout="constrained")
    ax.plot(scan.t0_ms,scan.pearson_r,lw=1)
    ax.axvline(metrics["t0_ms"],color="orange",ls="--",label=f"t0={metrics['t0_ms']:.3f} ms")
    ax.set(xlabel="Desfase candidato t0 [ms]",ylabel="Correlación Pearson",
           title=f"{shot} | intervalo fijo 0,1 ms; solo se estima t0")
    ax.legend();ax.grid(alpha=.2)
    fig.savefig(output_directory/"offset_objective.png",dpi=130);plt.close(fig)
    for filename,digest in sources.items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != digest:
            raise RuntimeError("An optical source changed during synchronization")
    return metrics,df
