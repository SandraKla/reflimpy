"""Matplotlib helpers for reference-limit plots."""

from collections.abc import Sequence

import numpy as np

try:
    from matplotlib.axes import Axes
except ModuleNotFoundError as error:
    if error.name != "matplotlib":
        raise
    raise ImportError(
        "Plotting requires Matplotlib. Install reflimpy[plot]."
    ) from error


def _get_axes(ax: Axes | None) -> Axes:
    if ax is None:
        from matplotlib import pyplot as plt

        _, ax = plt.subplots()
    elif not isinstance(ax, Axes):
        raise TypeError("ax must be a Matplotlib Axes or None")
    return ax


def plot_truncated_qqplot(
    theoretical_quantiles: np.ndarray,
    sample_quantiles: np.ndarray,
    *,
    slope: float,
    intercept: float,
    limits: tuple[float, float],
    lognormal: bool,
    digits: int,
    ax: Axes | None,
    main: str,
    xlab: str,
    ylab: str,
) -> None:
    """Draw the fitted line and reported limits on the regression scale."""
    ax = _get_axes(ax)

    z = np.array([-1.96, 1.96])
    positions = np.asarray(limits)
    if lognormal:
        # A small positive limit can round to zero. Keep its fitted
        # coordinate in that case, since log(0) is undefined.
        fitted = intercept + slope * z
        positions = np.log(positions, out=fitted, where=positions > 0)

    lower, upper = positions
    span = upper - lower
    if span > 0 and not np.isclose(lower, upper, rtol=1e-12, atol=0):
        ax.set_ylim(lower - 0.2 * span, upper + 0.2 * span)
    ax.set(xlim=(-3, 3), title=main, xlabel=xlab, ylabel=ylab)

    ax.axvline(0, color="black", linewidth=1)
    for x in z:
        ax.axvline(x, color="black", linestyle="--", linewidth=1)
    for y in positions:
        ax.axhline(y, color="lime", linewidth=2)

    ax.scatter(
        theoretical_quantiles,
        sample_quantiles,
        facecolors="none" if lognormal else "blue",
        edgecolors="black" if lognormal else "blue",
        s=15,
        zorder=3,
    )
    x_line = np.array([-3, 3])
    ax.plot(x_line, intercept + slope * x_line, color="blue", linewidth=2)
    ax.scatter(z, positions, color="lime", s=40, zorder=4)
    for x, y, limit in zip(z, positions, limits):
        ax.annotate(
            f"{limit:.{digits}f}",
            (x, y),
            xytext=(6, -7) if x < 0 else (-6, 7),
            textcoords="offset points",
            ha="left" if x < 0 else "right",
            va="top" if x < 0 else "bottom",
        )

    if lognormal:
        # Use reflimR's ticks when they cover the visible range.
        ticks = np.array([50, 100, 150, 200, 300, 400, 500, 1000, 1500])
        ticks = ticks / 10.0**digits
        y_min, y_max = ax.get_ylim()
        visible = ticks[(np.log(ticks) >= y_min) & (np.log(ticks) <= y_max)]
        if visible.size >= 3:
            ax.set_yticks(np.log(visible), labels=[f"{t:g}" for t in visible])
        else:
            ax.yaxis.set_major_formatter(lambda y, _: f"{np.exp(y):g}")


def plot_ri_hist(
    edges: np.ndarray,
    heights: np.ndarray,
    grid: np.ndarray,
    observed: np.ndarray,
    fitted: np.ndarray,
    *,
    percent_normal: float,
    limits: Sequence[float],
    tolerance: dict[str, float],
    colors: dict[str, str],
    targets: Sequence[float] | None,
    target_tolerance: dict[str, float] | None,
    digits: int,
    main: str,
    xlab: str,
    ax: Axes | None,
) -> None:
    """Draw the histogram, three density curves and tolerance bands."""
    ax = _get_axes(ax)
    peak = observed.max()
    scaled = fitted * (percent_normal / 100)
    ax.bar(
        edges[:-1], heights, width=np.diff(edges), align="edge",
        facecolor="white", edgecolor="0.75", linewidth=0.8,
    )

    def bands(bounds: dict[str, float], palette: dict[str, str] | None = None):
        for side in ("lower", "upper"):
            left = bounds[f"{side}_lim_low"]
            right = bounds[f"{side}_lim_upp"]
            color = palette[f"{side}_limit"] if palette else "grey"
            color = {"grey": "0.7", "green": "lime"}.get(color, color)
            ax.fill_between(
                [left, right], 0, 0.8 * peak, color=color, alpha=0.5,
                linewidth=0,
            )

    if target_tolerance is not None:
        bands(target_tolerance)
    bands(tolerance, colors)

    ax.plot(grid, observed, color="black", linestyle=":", linewidth=0.9)
    ax.plot(grid, scaled, color="blue", linewidth=1.5)
    # reflimR subtracts the unscaled fitted density, not the blue curve.
    ax.plot(
        grid, np.maximum(observed - fitted, 0),
        color="red", linestyle="--", linewidth=0.9,
    )

    def markers(pair: Sequence[float], style: str, height: float, color: str):
        ax.vlines(
            pair, 0, 0.8 * peak, color="black", linestyles=style, linewidth=0.9,
        )
        for value in pair:
            label = np.format_float_positional(round(float(value), digits), trim="-")
            ax.text(
                value, height * peak, label, ha="center", va="center",
                color=color, clip_on=True,
            )

    markers(limits, "--", 0.85, "black")
    if targets is not None:
        markers(targets, "-", 0.92, "0.55")

    # R graphics pads each axis by four percent of its range.
    pad = 0.04 * (edges[-1] - edges[0])
    top = max(peak, scaled.max())
    ax.set_title(main, fontweight="bold", pad=10)
    ax.set(
        xlabel=xlab, yticks=[],
        xlim=(edges[0] - pad, edges[-1] + pad),
        ylim=(-0.04 * top, 1.04 * top),
    )
