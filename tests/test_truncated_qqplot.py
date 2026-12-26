import numpy as np
import pytest
from matplotlib.figure import Figure

from reflimpy import truncated_qqplot


def test_truncated_qqplot_matches_r_for_normal_data():
    values = np.linspace(80, 120, 200)

    output = truncated_qqplot(
        values,
        lognormal=False,
        apply_rounding=False,
    )
    result = output["result"]

    assert output["lognormal"] is False
    assert result["mean"] == pytest.approx(100.0338968390)
    assert result["sd"] == pytest.approx(14.0594810681)
    assert result["lower_lim"] == pytest.approx(72.4773139456)
    assert result["upper_lim"] == pytest.approx(127.5904797325)


def test_truncated_qqplot_matches_r_for_lognormal_data():
    values = np.exp(
        np.linspace(np.log(20), np.log(150), 200)
    )

    output = truncated_qqplot(
        values,
        lognormal=True,
        apply_rounding=False,
    )
    result = output["result"]

    assert output["lognormal"] is True
    assert result["mean_log"] == pytest.approx(4.005)
    assert result["sd_log"] == pytest.approx(0.708)
    assert result["lower_lim"] == pytest.approx(13.6917738312)
    assert result["upper_lim"] == pytest.approx(219.8591925558)


def test_truncated_qqplot_applies_rounding():
    values = np.linspace(80, 120, 200)

    output = truncated_qqplot(
        values,
        lognormal=False,
    )

    assert output["result"]["lower_lim"] == 72.0
    assert output["result"]["upper_lim"] == 128.0


def test_truncated_qqplot_detects_distribution():
    values = np.exp(
        np.linspace(np.log(20), np.log(150), 200)
    )

    output = truncated_qqplot(values)

    assert output["lognormal"] is True


def test_truncated_qqplot_removes_missing_values():
    values = np.append(np.linspace(80, 120, 200), np.nan)

    output = truncated_qqplot(
        values,
        lognormal=False,
    )

    assert output["result"] is not None


def test_truncated_qqplot_warns_for_small_sample():
    values = np.linspace(80, 120, 100)

    with pytest.warns(UserWarning, match="At least 200"):
        output = truncated_qqplot(values)

    assert output == {"result": None, "lognormal": None}


@pytest.mark.parametrize(
    "values, expected_message",
    [
        (
            np.linspace(1, 10, 39),
            "at least 40 values",
        ),
        (
            [1, 2, 3, 0] * 50,
            "only positive values",
        ),
        (
            [1, 2, 3, -1] * 50,
            "only positive values",
        ),
    ],
)
def test_truncated_qqplot_rejects_invalid_values(
    values,
    expected_message,
):
    with pytest.raises(ValueError, match=expected_message):
        truncated_qqplot(values)


@pytest.mark.parametrize("perc_trunc", [0, 50, np.inf])
def test_truncated_qqplot_rejects_invalid_truncation(
    perc_trunc,
):
    values = np.linspace(80, 120, 200)

    with pytest.raises(ValueError, match="between 0 and 50"):
        truncated_qqplot(values, perc_trunc=perc_trunc)


def test_normal_plot_uses_reported_limits_and_unrounded_fit():
    values = np.linspace(80, 120, 200)
    ax = Figure().subplots()
    output = truncated_qqplot(
        values,
        lognormal=False,
        plot_it=True,
        ax=ax,
        main="Normal",
        xlab="Expected",
        ylab="Observed",
    )
    assert output == truncated_qqplot(values, lognormal=False)
    assert (ax.get_title(), ax.get_xlabel(), ax.get_ylabel()) == (
        "Normal",
        "Expected",
        "Observed",
    )
    assert ax.get_xlim() == (-3, 3)
    points, markers = ax.collections
    np.testing.assert_allclose(
        points.get_offsets()[:, 1], np.linspace(80, 120, 100)
    )
    np.testing.assert_allclose(
        markers.get_offsets(), [[-1.96, 72], [1.96, 128]]
    )
    assert [text.get_text() for text in ax.texts] == ["72", "128"]
    guides = [line for line in ax.lines if line.get_color() == "black"]
    assert sorted(
        (line.get_xdata()[0], line.get_linestyle()) for line in guides
    ) == [(-1.96, "--"), (0, "-"), (1.96, "--")]
    limits = [line for line in ax.lines if line.get_color() == "lime"]
    assert [line.get_ydata()[0] for line in limits] == [72, 128]
    (fit,) = [line for line in ax.lines if line.get_color() == "blue"]
    result = output["result"]
    np.testing.assert_allclose(
        fit.get_ydata(), result["mean"] + result["sd"] * fit.get_xdata()
    )


def test_lognormal_plot_labels_use_original_units():
    values = np.geomspace(20, 150, 200)
    ax = Figure().subplots()
    output = truncated_qqplot(values, plot_it=True, ax=ax)
    assert output["lognormal"] is True
    result = output["result"]
    limits = [result["lower_lim"], result["upper_lim"]]
    points, markers = ax.collections
    np.testing.assert_allclose(
        points.get_offsets()[:, 1], np.linspace(np.log(20), np.log(150), 100)
    )
    np.testing.assert_allclose(markers.get_offsets()[:, 1], np.log(limits))
    assert [text.get_text() for text in ax.texts] == ["13.7", "219.9"]
    np.testing.assert_allclose(
        [float(label.get_text()) for label in ax.get_yticklabels()],
        np.exp(ax.get_yticks()),
    )


def test_lognormal_plot_handles_lower_limit_rounded_to_zero():
    ax = Figure().subplots()
    with np.errstate(divide="raise"):
        output = truncated_qqplot(
            np.exp(np.linspace(-6, 6, 201)),
            lognormal=True,
            plot_it=True,
            ax=ax,
        )
    assert output["result"]["lower_lim"] == 0
    markers = ax.collections[1].get_offsets()
    assert np.isfinite(np.asarray(markers)).all()
    assert not np.ma.is_masked(markers)


def test_plot_creates_figure_only_when_requested(monkeypatch):
    from matplotlib import pyplot as plt

    fig = Figure()
    monkeypatch.setattr(plt, "subplots", lambda: (fig, fig.subplots()))
    values = np.linspace(80, 120, 200)
    expected = truncated_qqplot(values, apply_rounding=False)
    with pytest.warns(UserWarning, match="At least 200"):
        truncated_qqplot(values[:100], plot_it=True)
    assert not fig.axes
    output = truncated_qqplot(values, plot_it=True, apply_rounding=False)
    assert output == expected
    assert fig.axes[0].get_title() == "Q-Q plot"


def test_plot_rejects_invalid_options():
    values = np.linspace(80, 120, 200)
    with pytest.raises(TypeError, match="plot_it"):
        truncated_qqplot(values, plot_it="yes")
    with pytest.raises(TypeError, match="ax"):
        truncated_qqplot(values, plot_it=True, ax=42)
