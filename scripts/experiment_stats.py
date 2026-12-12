import csv
import math
import random
import argparse
from pathlib import Path
from collections.abc import Sequence


def cuped_adjust(
    y: Sequence[float],
    x_pre: Sequence[float],
) -> tuple[list[float], float]:
    """Apply CUPED variance reduction using a pre-experiment covariate x_pre."""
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


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation for standard normal inverse CDF."""
    a = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.383577518672690e2,
        -3.066479806614716e1,
        2.506628277459239,
    ]
    b = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ]
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    num = ((((a[0] * q + a[1]) * q + a[2]) * q + a[3]) * q + a[4]) * q + a[5]
    den = ((((b[0] * q + b[1]) * q + b[2]) * q + b[3]) * q + b[4]) * q + 1.0
    return (
        -(num / den)
        if p < 0.5
        else (
            (
                (
                    (
                        (
                            (
                                (a[0] * math.sqrt(-2.0 * math.log(1.0 - p)) + a[1])
                                * math.sqrt(-2.0 * math.log(1.0 - p))
                                + a[2]
                            )
                            * math.sqrt(-2.0 * math.log(1.0 - p))
                            + a[3]
                        )
                        * math.sqrt(-2.0 * math.log(1.0 - p))
                        + a[4]
                    )
                    * math.sqrt(-2.0 * math.log(1.0 - p))
                    + a[5]
                )
                / (
                    (
                        (
                            (
                                (b[0] * math.sqrt(-2.0 * math.log(1.0 - p)) + b[1])
                                * math.sqrt(-2.0 * math.log(1.0 - p))
                                + b[2]
                            )
                            * math.sqrt(-2.0 * math.log(1.0 - p))
                            + b[3]
                        )
                        * math.sqrt(-2.0 * math.log(1.0 - p))
                        + b[4]
                    )
                    * math.sqrt(-2.0 * math.log(1.0 - p))
                    + 1.0
                )
            )
            if p > 0.5
            else 0.0
        )
    )


def required_sample_size(
    baseline_rate: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
    cuped_reduction: float = 0.0,
) -> int:
    """Estimate sample size per arm for a two-proportion z-test with CUPED."""
    z_alpha = _norm_ppf(1.0 - alpha / 2.0)
    z_beta = _norm_ppf(power)
    p1 = baseline_rate
    p2 = baseline_rate + mde
    var = p1 * (1.0 - p1) + p2 * (1.0 - p2)
    n = ((z_alpha + z_beta) ** 2 * var) / (mde**2)
    return max(1, math.ceil(n * (1.0 - min(max(cuped_reduction, 0.0), 0.9))))


def simulate_experiment(
    n_rows: int = 200,
    corr: float = 0.85,
    seed: int = 42,
) -> list[tuple[float, float]]:
    """Generate correlated (y, x_pre) rows for CUPED CSV upload."""
    rng = random.Random(seed)
    rows: list[tuple[float, float]] = []
    noise_scale = math.sqrt(max(0.0, 1.0 - corr**2))
    for _ in range(n_rows):
        x_pre = rng.gauss(10.0, 2.0)
        y = corr * x_pre + noise_scale * rng.gauss(0.0, 2.0) + 1.5
        rows.append((round(y, 4), round(x_pre, 4)))
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate CUPED CSV for ab-rank-lab.")
    parser.add_argument("-n", "--rows", type=int, default=200)
    parser.add_argument("-o", "--output", type=Path, default=Path("sample_cuped.csv"))
    args = parser.parse_args(argv)

    with args.output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["y", "x_pre"])
        writer.writerows(simulate_experiment(args.rows))


if __name__ == "__main__":
    main()
