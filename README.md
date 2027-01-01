# reflimpy

Python package for the estimation of reference limits from routine laboratory
results.

## Example workflow

An example showing how to call the R package
[`reflimR`](https://cran.r-project.org/package=reflimR) from Python is available
as a [GitHub Gist](https://gist.github.com/SandraKla/63be08f665428d25eed8b9decd4e5a1e).

## Truncated Q-Q plot

Install the optional plotting dependency from the project directory:

```powershell
python -m pip install -e ".[plot]"
```

```python
import matplotlib.pyplot as plt
import numpy as np

from reflimpy import iboxplot, truncated_qqplot

values = np.random.default_rng(42).lognormal(mean=4, sigma=0.35, size=1000)
sample = iboxplot(values, lognormal=True)
fig, ax = plt.subplots()
estimate = truncated_qqplot(
    sample["truncated"],
    lognormal=sample["lognormal"],
    plot_it=True,
    ax=ax,
    main="Truncated Q-Q plot",
    ylab="Sample quantiles (original units)",
)
print(estimate["result"])
plt.show()
```

By default, `truncated_qqplot()` only computes the estimates. With
`plot_it=True`, it draws on `ax` or creates a new figure if `ax` is omitted.
Use `main`, `xlab`, and `ylab` to customize the title and axis labels.
For lognormal data, the fit uses natural logarithms and the y-axis labels
and reference limits show the original units.

## Reference interval histogram

With the same plotting extra, run `python examples/plot_ri_hist.py` to
display two fits and save the figure to `examples/ri_hist.png`.
To plot the Q-Q estimate from the example above:

```python
from reflimpy import ri_hist

fit = estimate["result"]
summary = ri_hist(
    values,
    lognormal=True,
    stats=(fit["mean_log"], fit["sd_log"]),
    limits=(fit["lower_lim"], fit["upper_lim"]),
    percent_normal=sample["percent_normal"],
)
plt.show()
```

Use the original measurements for the histogram. For a normal fit use
`lognormal=False` and `stats=(fit["mean"], fit["sd"])`. The blue curve
shows the fitted density scaled by `percent_normal / 100`. The dashed red
curve shows the positive part of the observed density minus the unscaled
fit. Supply `targets=(lower, upper)` to compare limits and color the
tolerance bands. The returned `summary["interpretation"]` gives the deviation
of each limit or `None` for each when targets are omitted.

## Development

Install the package in editable mode with its test dependencies:

```powershell
python -m pip install -e ".[test]"
```

Run the test suite:

```powershell
python -m pytest
```
