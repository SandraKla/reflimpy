"""Plot a normal fit and a lognormal mixture with target limits."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from reflimpy import ri_hist


def main():
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

    # stats and limits can come from truncated_qqplot or an external fit.
    values = np.r_[rng.normal(100, 10, 500), rng.normal(140, 12, 60)]
    normal = ri_hist(
        values,
        lognormal=False,
        stats=(100, 10),
        limits=(80, 120),
        percent_normal=89,
        targets=(80, 126),
        main="Normal fit",
        ax=axes[0],
    )
    print("Normal:", normal)

    # Adapted from the ri_hist example in reflimR 1.1.0.
    reference = rng.lognormal(3, 0.3, 800)
    mixture = np.r_[reference, rng.lognormal(3.5, 0.4, 200)]
    lognormal = ri_hist(
        mixture,
        lognormal=True,
        stats=(3, 0.3),
        limits=np.quantile(reference, [0.025, 0.975]),
        percent_normal=80,
        targets=np.quantile(mixture, [0.025, 0.975]),
        main="Lognormal fit",
        ax=axes[1],
    )
    print("Lognormal:", lognormal)

    output = Path(__file__).with_name("ri_hist.png")
    fig.savefig(output, dpi=125)
    print("Saved", output)
    plt.show()


if __name__ == "__main__":
    main()
