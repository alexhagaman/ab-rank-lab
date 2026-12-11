from scripts.experiment_stats import cuped_adjust


def test_cuped_adjust_reduces_variance_for_correlated_covariate():
    y = [10.0, 14.0, 11.0, 19.0, 13.0, 21.0]
    x_pre = [9.0, 13.0, 10.0, 18.0, 12.0, 20.0]
    adjusted, reduction_pct = cuped_adjust(y, x_pre)
    assert len(adjusted) == len(y)
    assert reduction_pct > 90.0
