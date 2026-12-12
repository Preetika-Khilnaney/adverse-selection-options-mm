import numpy as np

from omm import hawkes

TRUE = hawkes.HawkesParams(mu=np.array([0.3, 0.2]),
                           alpha=np.array([[0.4, 0.1], [0.15, 0.35]]), beta=2.0)


def test_mle_recovers_parameters():
    t, m = hawkes.simulate(TRUE, 20_000, np.random.default_rng(1))
    fit = hawkes.fit(t, m, d=2)
    assert np.allclose(fit.mu, TRUE.mu, rtol=0.1)
    assert np.allclose(fit.alpha, TRUE.alpha, atol=0.05)
    assert abs(fit.beta - TRUE.beta) / TRUE.beta < 0.1


def test_event_count_matches_stationary_rate():
    T = 20_000
    t, m = hawkes.simulate(TRUE, T, np.random.default_rng(2))
    expected = TRUE.stationary_rates() * T
    counts = np.bincount(m, minlength=2)
    assert np.allclose(counts, expected, rtol=0.05)


def test_time_rescaling_residuals_are_exponential():
    t, m = hawkes.simulate(TRUE, 10_000, np.random.default_rng(3))
    for r in hawkes.time_rescaling_residuals(t, m, TRUE):
        assert abs(r.mean() - 1) < 0.05
        assert abs(r.var() - 1) < 0.15


def test_intensity_uses_only_past_events():
    t = np.array([0.0, 1.0, 1.0 + 1e-9])
    m = np.array([0, 0, 0])
    lam = hawkes.intensity_before_events(t, m, TRUE)
    assert np.isclose(lam[0, 0], TRUE.mu[0])  # nothing before the first event
    assert lam[2, 0] > lam[1, 0]              # the second event has now been seen
