from collections.abc import Sequence


def cuped_adjust(
    y: Sequence[float],
    x_pre: Sequence[float],
) -> tuple[list[float], float]:
    """Apply CUPED variance reduction using a pre-experiment covariate x_pre.

    Returns (adjusted_outcomes, variance_reduction_pct).
    """
    if len(y) != len(x_pre):
        raise ValueError("y and x_pre must have the same length.")
    n = len(y)
    if n < 2:
        return list(y), 0.0

    mean_y = sum(y) / n
    mean_x = sum(x_pre) / n

    cov_xy = sum((yi - mean_y) * (xi - mean_x) for yi, xi in zip(y, x_pre))
    var_x = sum((xi - mean_x) ** 2 for xi in x_pre)
    var_y = sum((yi - mean_y) ** 2 for yi in y)

    if var_x == 0.0 or var_y == 0.0:
        return list(y), 0.0

    theta = cov_xy / var_x
    adjusted = [yi - theta * (xi - mean_x) for yi, xi in zip(y, x_pre)]

    mean_adj = sum(adjusted) / n
    var_adj = sum((ai - mean_adj) ** 2 for ai in adjusted)
    reduction_pct = max(0.0, (1.0 - (var_adj / var_y)) * 100.0)
    return adjusted, round(reduction_pct, 2)