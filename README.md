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

## Development

Install the package in editable mode with its test dependencies:

```powershell
python -m pip install -e ".[test]"
```

Run the test suite:

```powershell
python -m pytest
```
