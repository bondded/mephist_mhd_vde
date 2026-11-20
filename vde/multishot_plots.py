"""Diagnostic figures sharing index and absolute image-coordinate conventions."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .video import frame_grid
from .multishot import CONFIGURATIONS
from .centroid import optical_vertical


def review_frames(frames, windows, shot):
    indices = sorted(set(windows.initial + windows.final + windows.terminal
                         + (max(windows.initial)+1, min(windows.final)-1)))
    fig = frame_grid(frames[indices], title=f"{shot} | visual window review", columns=10)
    for ax, k in zip(fig.axes, indices):
        label = "initial dark" if k in windows.initial else (
            "final dark" if k in windows.final else "terminal" if k in windows.terminal else "boundary")
        ax.set_title(f"{k}: {label}", fontsize=7)
    return fig


def terminal_overlay(frames, windows, results, shot):
    columns = min(5, len(windows.terminal))
    rows = (len(windows.terminal)+columns-1)//columns
    fig, axes = plt.subplots(rows, columns, figsize=(columns*3, rows*7), squeeze=False)
    colors = dict(main="lime", S1="orange", S2="cyan", S3="magenta")
    for ax, k in zip(axes.flat, windows.terminal):
        ax.imshow(frames[k], origin="upper", interpolation="nearest")
        for name, result in results.items():
            row = result.observables.iloc[k]
            if np.isfinite(row.y_c_px):
                ax.scatter(row.x_c_px, row.y_c_px, s=65, marker="+" if row.centroid_valid else "x",
                           color=colors[name], label=name)
        roi = CONFIGURATIONS["main"].roi
        ax.add_patch(Rectangle((roi.x0-.5,roi.y0-.5),roi.x1-roi.x0,roi.y1-roi.y0,
                               fill=False,edgecolor="white",lw=.5))
        ax.set(title=f"{shot} | index {k}", xlabel="Column [absolute px]", ylabel="Row [absolute px]")
    for ax in list(axes.flat)[len(windows.terminal):]:
        ax.set_axis_off()
    axes.flat[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Original RGB | + detected; x below criterion | no terminal emission discarded")
    fig.tight_layout(rect=(0,0,1,.97))
    return fig


def compare_scalar(results, column, ylabel):
    fig, ax = plt.subplots(figsize=(11,5))
    for shot, methods in results.items():
        df = methods["main"].observables
        line, = ax.plot(df.frame_index, df[column], alpha=.35, lw=1)
        detected = df.centroid_valid
        ax.plot(df.loc[detected,"frame_index"], df.loc[detected,column], "o-",
                ms=3, color=line.get_color(), label=str(shot))
    if column == "y_c_px":
        ax.set_ylim(1239.5,35.5)
    ax.set(xlabel="Frame index (no inter-shot time alignment)", ylabel=ylabel,
           title="Main configuration | faint: all results; markers: detectable")
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    return fig


def compare_profiles(results):
    fig, axes = plt.subplots(2,2,figsize=(13,10),layout="constrained")
    vmax = max(methods["main"].profiles.max() for methods in results.values())
    for ax, (shot, methods) in zip(axes.flat, results.items()):
        result = methods["main"]
        roi = result.metadata["configuration"]["roi"]
        height = result.metadata["image_height"]
        bottom, top = optical_vertical([roi["y1"]-.5, roi["y0"]-.5], height)
        im = ax.imshow(result.profiles.T, origin="upper", aspect="auto", interpolation="nearest",
                       extent=(-.5,len(result.profiles)-.5,bottom,top), vmin=0, vmax=vmax, cmap="magma")
        df = result.observables
        ax.plot(df.frame_index, df.z_opt_px, color="cyan",lw=.5,alpha=.4)
        d = df.centroid_valid
        ax.scatter(df.loc[d,"frame_index"],df.loc[d,"z_opt_px"],s=8,color="cyan")
        ax.set(title=str(shot),xlabel="Frame index",ylabel="z_opt [optical px, upwards]")
    fig.colorbar(im,ax=axes.ravel().tolist(),label="P(z_opt,k), common linear digital scale")
    return fig


def sensitivity_plot(results, differences, windows, shot, *, common_only=False):
    """Plot trajectories/deltas, optionally restricting both curves to common detection."""
    fig, axes = plt.subplots(3,4,figsize=(18,11),layout="constrained")
    main = results["main"].observables
    for row, name in enumerate(("S1","S2","S3")):
        alt = results[name].observables
        diff = differences[name]
        for col, coord in enumerate(("x_c_px","z_opt_px")):
            ax = axes[row,col]
            for label, df in (("main",main),(name,alt)):
                mask = diff.common_detectable if common_only else df.centroid_valid
                if not common_only:
                    ax.plot(df.frame_index,df[coord],alpha=.25,lw=.8)
                ax.plot(df.frame_index,df[coord].where(mask),"o-",ms=2,label=label)
            ax.set(title=f"{shot} | {name}: {coord}",xlabel="Frame index",ylabel="Absolute px")
            if coord=="y_c_px": ax.set_ylim(1239.5,35.5)
            ax.legend(fontsize=8)
            ax = axes[row,col+2]
            ax.plot(diff.frame_index,diff[f"delta_{coord}"].where(diff.common_detectable),"o-",ms=3)
            ax.axhline(0,color="gray",lw=.7)
            ax.set(title=f"{name} - main | {coord}",xlabel="Frame index",ylabel="Difference [px]")
        for ax in axes[row]:
            ax.axvspan(min(windows.terminal)-.5,max(windows.terminal)+.5,color="orange",alpha=.12)
            ax.grid(alpha=.2)
    return fig
