"""Regression checks against reflimR 1.1.0 with R 4.6.1."""

import numpy as np
import pytest
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure

from reflimpy import ri_hist


@pytest.fixture
def ax():
    return Figure().subplots()


def test_sturges_and_observed_density_match_r(ax):
    # R: hist(seq(80, 120, length.out=100), plot=FALSE) and density(x).
    result = ri_hist(
        np.linspace(80, 120, 100), False, (100, 10), (80, 120), 75, ax=ax
    )
    assert result == {
        "lognormal": False,
        "percent_normal": 75,
        "interpretation": {"lower_limit": None, "upper_limit": None},
    }
    np.testing.assert_allclose([p.get_x() for p in ax.patches], np.arange(80, 120, 5))
    np.testing.assert_allclose(
        [p.get_height() for p in ax.patches],
        [0.026, 0.024, 0.026, 0.024, 0.024, 0.026, 0.024, 0.026],
    )
    observed, blue, red = ax.lines
    assert observed.get_xydata().shape == (512, 2)
    np.testing.assert_allclose(
        observed.get_xydata()[[0, 50, 128, 255, 400, 511]],
        [
            [67.4003458355776, 0.000039038154147693],
            [73.7799259068931, 0.00187906868873071],
            [83.7320708181454, 0.0204320242533587],
            [99.9362041992868, 0.0247499764123684],
            [118.436986406102, 0.0164058014736228],
            [132.599654164422, 0.000039038154147688],
        ],
        atol=1e-12, rtol=1e-10,
    )
    z = (observed.get_xdata() - 100) / 10
    fit = np.exp(-z**2 / 2) / (10 * np.sqrt(2 * np.pi))
    np.testing.assert_allclose(blue.get_ydata(), 0.75 * fit)
    np.testing.assert_allclose(red.get_ydata(), np.maximum(observed.get_ydata() - fit, 0))
    assert [line.get_linestyle() for line in ax.lines] == [":", "-", "--"]
    assert [text.get_text() for text in ax.texts] == ["80", "120"]


def test_large_sample_bins_and_target_interpretation_match_r(ax):
    # Observations on an internal break go in the bin to its left.
    result = ri_hist(
        np.linspace(80, 120, 201), False, (100, 10), (80, 120), 80,
        targets=(82, 110), main="Example", xlab="Value", ax=ax,
    )
    assert result["interpretation"] == {
        "lower_limit": "within tolerance",
        "upper_limit": "markedly increased",
    }
    assert ax.get_title() == "Example"
    assert ax.get_xlabel() == "Value"
    assert ax.get_yticks().size == 0
    np.testing.assert_allclose([p.get_width() for p in ax.patches], 4)
    np.testing.assert_allclose(
        [p.get_height() * 201 * 4 for p in ax.patches], [1] + [20] * 10 + [0]
    )
    bands = [c for c in ax.collections if isinstance(c, PolyCollection)]
    assert len(bands) == 4
    for band, expected in zip(
        bands, [(79.1, 84.9), (106.3, 113.7), (76.6, 83.4), (115.3, 124.7)]
    ):
        x = band.get_paths()[0].vertices[:, 0]
        np.testing.assert_allclose([x.min(), x.max()], expected)
    np.testing.assert_allclose(bands[2].get_facecolor()[0], [0, 1, 0, 0.5])
    np.testing.assert_allclose(bands[3].get_facecolor()[0], [1, 0, 0, 0.5])
    markers = [c for c in ax.collections if isinstance(c, LineCollection)]
    np.testing.assert_allclose(
        [[segment[0, 0] for segment in line.get_segments()] for line in markers],
        [[80, 120], [82, 110]],
    )


def test_lognormal_support_and_unscaled_difference(ax):
    values = np.geomspace(0.1, 50, 100)
    with np.errstate(divide="raise", invalid="raise"):
        ri_hist(values, True, (1, 0.6), (0.8, 9), 40, ax=ax)
    observed, blue, red = ax.lines
    x = observed.get_xdata()
    assert np.any(x < 0)
    fit = np.zeros_like(x)
    positive = x > 0
    z = (np.log(x[positive]) - 1) / 0.6
    fit[positive] = np.exp(-z**2 / 2) / (x[positive] * 0.6 * np.sqrt(2 * np.pi))
    np.testing.assert_allclose(blue.get_ydata(), 0.4 * fit)
    np.testing.assert_allclose(red.get_ydata(), np.maximum(observed.get_ydata() - fit, 0))


@pytest.mark.parametrize("remove, bins", [(True, 12), (False, 126)])
def test_extreme_filter_uses_sample_size_before_filtering(ax, remove, bins):
    x = np.r_[np.linspace(80, 120, 199), 500, np.nan]
    original = x.copy()
    ri_hist(x, False, (100, 10), (80, 120), 90, remove_extremes=remove, ax=ax)
    assert len(ax.patches) == bins
    assert all(p.get_width() == pytest.approx(4) for p in ax.patches)
    assert sum(p.get_width() * p.get_height() for p in ax.patches) == pytest.approx(1)
    np.testing.assert_array_equal(x, original)


def test_zero_iqr_keeps_values_at_cutoff_and_creates_axes(monkeypatch):
    from matplotlib import pyplot as plt

    fig = Figure()
    monkeypatch.setattr(plt, "subplots", lambda: (fig, fig.subplots()))
    ri_hist(np.r_[np.full(40, 100), 200], False, (100, 10), (80, 120), 100)
    (ax,) = fig.axes
    assert np.all(np.isfinite(ax.lines[0].get_ydata()))
    assert ax.lines[0].get_xdata().mean() == pytest.approx(100)


def test_distant_outlier_keeps_its_mass_without_allocating_empty_bins(ax):
    values = np.r_[np.linspace(80, 120, 199), 1e8]
    ri_hist(
        values, False, (100, 10), (80, 120), 90, remove_extremes=False, ax=ax
    )
    assert len(ax.patches) < 100
    occupied = [p for p in ax.patches if p.get_height() > 0]
    assert occupied[-1].get_width() == pytest.approx(4)
    assert occupied[-1].get_height() == pytest.approx(1 / (200 * 4))


def test_missing_values_and_slight_deviation(ax):
    output = ri_hist(
        [*np.linspace(80, 120, 40), None], False, (100, 10), (80, 120),
        89, targets=(80, 126), ax=ax,
    )
    assert output["interpretation"]["upper_limit"] == "slightly decreased"
    bands = [c for c in ax.collections if isinstance(c, PolyCollection)]
    np.testing.assert_allclose(bands[-1].get_facecolor()[0], [1, 1, 0, 0.5])


@pytest.mark.parametrize(
    "change, error, message",
    [
        ({"x": [1] * 39 + [np.nan]}, ValueError, "at least 40"),
        ({"x": np.ones((40, 2))}, ValueError, "one-dimensional"),
        ({"x": ["bad"] * 40}, TypeError, "numeric"),
        ({"x": [0] * 40}, ValueError, "positive"),
        ({"x": [np.inf] * 40}, ValueError, "finite"),
        ({"stats": [0]}, ValueError, "stats"),
        ({"stats": (100, 0)}, ValueError, "standard deviation"),
        ({"stats": (np.nan, 1)}, ValueError, "finite"),
        ({"stats": ("100", 10)}, TypeError, "real numbers"),
        ({"limits": (120, 80)}, ValueError, "limits"),
        ({"targets": (0, 100)}, ValueError, "targets"),
        ({"percent_normal": -1}, ValueError, "percent_normal"),
        ({"percent_normal": 101}, ValueError, "percent_normal"),
        ({"percent_normal": np.nan}, ValueError, "percent_normal"),
        ({"percent_normal": True}, TypeError, "percent_normal"),
        ({"lognormal": "False"}, TypeError, "lognormal"),
        ({"remove_extremes": 1}, TypeError, "remove_extremes"),
        ({"ax": 1}, TypeError, "ax"),
    ],
)
def test_invalid_arguments(ax, change, error, message):
    args = dict(
        x=np.linspace(80, 120, 40), lognormal=False, stats=(100, 10),
        limits=(80, 120), percent_normal=80, ax=ax,
    )
    with pytest.raises(error, match=message):
        ri_hist(**{**args, **change})
    assert not ax.has_data()
