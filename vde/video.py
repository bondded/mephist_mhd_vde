"""Decode videos in presentation order, without assigning experimental times.

Images retain their encoded orientation. RGB conversion is only a display
representation; no rotation, segmentation or intensity normalization is applied.
"""

from pathlib import Path
from collections.abc import Iterator

import av
import numpy as np


def iter_frames(path: str | Path) -> Iterator[np.ndarray]:
    """Yield every decoded frame as an H×W×3 RGB uint8 array.

    Indices are zero based and follow decoder presentation order. Container
    frame counts and playback rates are not used to infer acquisition timing.
    Decoder errors propagate; an empty video raises ValueError.
    """
    count = 0
    with av.open(str(path), mode="r") as container:
        if len(container.streams.video) != 1:
            raise ValueError(f"Expected one video stream: {path}")
        for frame in container.decode(video=0):
            count += 1
            yield frame.to_ndarray(format="rgb24")
    if count == 0:
        raise ValueError(f"No frames decoded: {path}")


def read_frames(path: str | Path) -> np.ndarray:
    """Return all frames as an N×H×W×3 array; reject varying frame shapes."""
    return np.stack(list(iter_frames(path)))


def frame_grid(frames: np.ndarray, *, title: str, columns: int = 10):
    """Plot every frame with its zero-based index and encoded aspect ratio."""
    import matplotlib.pyplot as plt

    if frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) == 0:
        raise ValueError("Expected a nonempty N×H×W×3 RGB array")
    if columns < 1:
        raise ValueError("columns must be positive")
    columns = min(columns, len(frames))
    rows = (len(frames) + columns - 1) // columns
    width = 1.3
    height = width * frames.shape[1] / frames.shape[2] + 0.25
    fig, axes = plt.subplots(rows, columns, figsize=(columns * width, rows * height),
                             squeeze=False)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.95,
                        wspace=0.08, hspace=0.12)
    for index, ax in enumerate(axes.flat):
        ax.set_axis_off()
        if index < len(frames):
            ax.imshow(frames[index], origin="upper", interpolation="nearest")
            ax.set_title(f"Índice {index}", fontsize=8)
    fig.suptitle(title)
    return fig
