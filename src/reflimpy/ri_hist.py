"""Reference interval histograms following reflimR 1.1.0."""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np

from ._rounding import adjust_digits
from .interpretation import _validate_limits, interpretation
from .limits import permissible_uncertainty

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def _density(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match R's density() with bw.nrd0 and the R >= 4.4 grid."""
    sd = float(np.std(values, ddof=1)) if np.ptp(values) else 0.0
    q1, q3 = np.quantile(values, [0.25, 0.75])
    scale = min(sd, (q3 - q1) / 1.34) or sd or values[0]
    bw = 0.9 * scale * values.size ** -0.2
    start = values.min() - 3 * bw
    stop = values.max() + 3 * bw

    # Linearly distribute each observation between adjacent grid points.
    n = 512
    grid, step = np.linspace(start - 4 * bw, stop + 4 * bw, n, retstep=True)
    position = (values - grid[0]) / step
    left = np.minimum(np.floor(position).astype(int), n - 2)
    fraction = position - left
    mass = np.bincount(left, weights=1 - fraction, minlength=n)
    mass += np.bincount(left + 1, weights=fraction, minlength=n)

    # A direct convolution on this fixed grid avoids a samples-by-grid array.
    offsets = np.arange(1 - n, n) * step / bw
    kernel = np.exp(-0.5 * offsets**2) / (bw * math.sqrt(2 * math.pi))
    smoothed = np.convolve(mass / values.size, kernel, mode="valid")
    x = np.linspace(start, stop, n)
    return x, np.interp(x, grid, smoothed)


def _fitted_density(
    grid: np.ndarray, mean: float, sd: float, lognormal: bool
) -> np.ndarray:
    """Evaluate dnorm or dlnorm, including zeros outside lognormal support."""
    if lognormal:
        positive = grid > 0
        x = grid[positive]
        density = np.zeros_like(grid)
        z = (np.log(x) - mean) / sd
        density[positive] = np.exp(-0.5 * z**2) / (sd * math.sqrt(2 * math.pi) * x)
        return density

    z = (grid - mean) / sd
    return np.exp(-0.5 * z**2) / (sd * math.sqrt(2 * math.pi))


def _histogram(
    values: np.ndarray, n: int, limits: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return bin edges and density heights for R's right-closed bins."""
    low, high = float(values.min()), float(values.max())
    if high == low:
        # A constant sample has no data range to use for binning.
        step = (limits[1] - limits[0]) / 10
        start = min(low, limits[0])
        count = max(10, math.ceil((high - start) / step))
    elif n < 200:
        # R hist(..., breaks="Sturges") rounds the suggested width via pretty().
        width = (high - low) / math.ceil(1 + math.log2(values.size))
        base = 10 ** math.floor(math.log10(width))
        index = np.searchsorted([1.4, 2.8, 7.0], width / base)
        step = base * (1, 2, 5, 10)[index]
        start = math.floor(low / step + 1e-10) * step
        count = math.ceil((high - start) / step - 1e-10)
    else:
        margin = 0.1 * (high - low)
        start = max(0.0, low - margin)
        stop = high + margin
        if stop < limits[1]:
            stop = limits[1] + margin
        step = (limits[1] - limits[0]) / 10
        # seq(from, to, by) stops before the next edge would exceed 'to'.
        # Add an edge when that would otherwise drop the last observation.
        count = max(
            1,
            math.floor((stop - start) / step + 1e-10),
            math.ceil((high - start) / step - 1e-10),
        )

    if count > max(1024, values.size):
        # A distant outlier can produce millions of empty bins. Collapse
        # empty runs while retaining both edges of every occupied bin.
        bins = np.ceil((values - start) / step - 1e-7).clip(1, count)
        breaks = np.unique(np.r_[0, bins - 1, bins, count])
    else:
        breaks = np.arange(count + 1)
    edges = start + breaks * step
    # R's hist() includes values on an interior edge in the bin to its left.
    indices = np.searchsorted(edges[1:-1] + 1e-7 * step, values)
    counts = np.bincount(indices, minlength=edges.size - 1)
    heights = counts / (values.size * np.diff(edges))
    return edges, heights


def ri_hist(
    x: Sequence[float],
    lognormal: bool,
    stats: Sequence[float],
    limits: Sequence[float],
    percent_normal: float,
    targets: Sequence[float] | None = None,
    remove_extremes: bool = True,
    main: str = "reflim",
    xlab: str = "x",
    *,
    ax: Axes | None = None,
) -> dict[str, object]:
    """Draw a reference interval histogram on supplied or new Matplotlib axes.

    Pass the original positive measurements in x, and (mean, sd) in stats
    (natural-log parameters for a lognormal fit). Limits and optional targets
    are pairs in the original units. percent_normal scales only the blue curve.
    By default, values above median + 8 IQR are omitted from the display.

    Return lognormal, percent_normal and the interpretation of both limits.
    Without targets each deviation is None. Call plt.show() or save the figure
    to display the plot.
    """
    values = np.asarray(x)
    if values.ndim != 1:
        raise ValueError("x must be one-dimensional")
    if values.dtype.kind == "O":
        # Treat Python None as missing, like R's NA.
        values = np.asarray([v for v in values if v is not None])
    if values.dtype.kind not in "iuf":
        raise TypeError("x must contain numeric values")
    values = values.astype(float, copy=False)
    values = values[~np.isnan(values)]
    if values.size < 40:
        raise ValueError("x must contain at least 40 values")
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("x must contain only finite positive values")
    if not isinstance(lognormal, bool):
        raise TypeError("lognormal must be a boolean")
    if not isinstance(remove_extremes, bool):
        raise TypeError("remove_extremes must be a boolean")
    if len(stats) != 2:
        raise ValueError("stats must contain a mean and a standard deviation")
    if any(isinstance(v, bool) or not isinstance(v, Real) for v in stats):
        raise TypeError("stats must contain real numbers")
    mean, sd = map(float, stats)
    if not math.isfinite(mean) or not math.isfinite(sd) or sd <= 0:
        raise ValueError("stats must be finite with a positive standard deviation")
    if isinstance(percent_normal, bool) or not isinstance(percent_normal, Real):
        raise TypeError("percent_normal must be a real number")
    if not 0 <= percent_normal <= 100:
        raise ValueError("percent_normal must be between 0 and 100")

    limits = _validate_limits(limits, "limits")
    if targets is None:
        tolerance = permissible_uncertainty(*limits)
        target_tolerance = None
        colors = {"lower_limit": "grey", "upper_limit": "grey"}
        deviations = {"lower_limit": None, "upper_limit": None}
    else:
        comparison = interpretation(limits, targets)
        tolerance = comparison["tolerance_limits"]
        target_tolerance = comparison["tolerance_targets"]
        colors = comparison["colors"]
        deviations = comparison["deviations"]

    n = values.size
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    if remove_extremes:
        values = values[values <= median + 8 * (q3 - q1)]

    edges, heights = _histogram(values, n, limits)
    grid, observed = _density(values)
    fitted = _fitted_density(grid, mean, sd, lognormal)

    from ._plotting import plot_ri_hist

    plot_ri_hist(
        edges,
        heights,
        grid,
        observed,
        fitted,
        percent_normal=percent_normal,
        limits=limits,
        tolerance=tolerance,
        colors=colors,
        targets=targets,
        target_tolerance=target_tolerance,
        digits=int(adjust_digits(median)["digits"]),
        main=main,
        xlab=xlab,
        ax=ax,
    )
    return {
        "lognormal": lognormal,
        "percent_normal": float(percent_normal),
        "interpretation": deviations,
    }
