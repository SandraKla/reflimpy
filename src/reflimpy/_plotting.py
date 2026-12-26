"""Matplotlib helpers for reference-limit plots."""

import numpy as np

try:
    from matplotlib.axes import Axes
except ModuleNotFoundError as error:
    if error.name != "matplotlib":
        raise
    raise ImportError(
        "Plotting requires Matplotlib. Install reflimpy[plot]."
    ) from error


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
    if ax is None:
        from matplotlib import pyplot as plt

        _, ax = plt.subplots()
    elif not isinstance(ax, Axes):
        raise TypeError("ax must be a Matplotlib Axes or None")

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
