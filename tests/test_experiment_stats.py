from scripts.experiment_stats import (
    cuped_adjust,
    required_sample_size,
    simulate_experiment,
)


def test_cuped_adjust_and_simulation():
    rows = simulate_experiment(n_rows=100, corr=0.9)
    y = [r[0] for r in rows]
    x_pre = [r[1] for r in rows]
    _, reduction_pct = cuped_adjust(y, x_pre)
    assert reduction_pct > 70.0


def test_required_sample_size_shrinks_with_cuped():
    n_base = required_sample_size(0.10, 0.02, cuped_reduction=0.0)
    n_cuped = required_sample_size(0.10, 0.02, cuped_reduction=0.4)
    assert n_cuped < n_base
