"""运行此脚本，比较正态和对数正态数据的截断 Q-Q 图。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from reflimpy import iboxplot, truncated_qqplot


def main():
    # 固定随机种子，便于重复运行并核对结果。
    rng = np.random.default_rng(42)
    samples = [
        ("Normal", rng.normal(100, 12, 1000), False),
        ("Lognormal", rng.lognormal(4, 0.35, 1000), True),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.65), layout="constrained")
    for ax, (name, values, is_log) in zip(axes, samples):
        # 传入原始正数，函数会自行处理对数转换。
        sample = iboxplot(values, lognormal=is_log)
        estimate = truncated_qqplot(
            sample["truncated"],
            lognormal=sample["lognormal"],
            plot_it=True,
            ax=ax,
            main=f"Truncated Q-Q plot  ·  {name}",
            xlab="Theoretical quantiles",
            ylab="Sample quantiles" + (" (log scale)" if is_log else ""),
        )
        print(name, estimate["result"])

    # 先保存到脚本所在目录，再打开绘图窗口。
    output = Path(__file__).with_name("qqplot.png")
    fig.savefig(output, dpi=125)
    print("图像已保存到", output)
    plt.show()


if __name__ == "__main__":
    main()
