import numpy as np
import pytest

from openretina.eval import information_gain as ig


def simulate(n_frames=300, n_repeats=10, a=(0.8, 2.0, 5.0), b=(0.4, 1.0, 2.0), seed=0):
    """Gamma-distributed true rates per frame, Poisson counts per repeat."""
    rng = np.random.default_rng(seed)
    a, b = np.array(a), np.array(b)
    rates = rng.gamma(a, 1 / b, size=(n_frames, len(a)))
    responses = rng.poisson(rates[:, None, :], size=(n_frames, n_repeats, len(a)))
    train = rng.poisson(rng.gamma(a, 1 / b, size=(5000, len(a))))
    return rates, responses, train


def test_moments_hand_example():
    # mean 1.75, var 2.1875 -> a = m^2 / (v - m) = 7, b = m / (v - m) = 4
    a, b = ig.fit_gamma_prior(np.array([[0], [1], [2], [4]]), method="moments")
    np.testing.assert_allclose([a[0], b[0]], [7.0, 4.0])


def test_underdispersed_neuron_gets_nan():
    counts = np.tile([[1, 0], [1, 3], [1, 0], [1, 5]], (10, 1))  # neuron 0 constant -> var < mean
    for method in ("moments", "ml"):
        a, b = ig.fit_gamma_prior(counts, method=method)
        assert np.isnan(a[0]) and np.isnan(b[0])
        assert np.isfinite(a[1]) and np.isfinite(b[1])


@pytest.mark.parametrize("method", ["moments", "ml", "optimize_gs"])
def test_prior_methods_recover_prior_mean(method):
    _, responses, train = simulate()
    a, b = ig.fit_gamma_prior(train, method=method, responses=responses)
    np.testing.assert_allclose(a / b, [2.0, 2.0, 2.5], rtol=0.15)


def test_optimize_gs_needs_responses():
    _, _, train = simulate()
    with pytest.raises(ValueError):
        ig.fit_gamma_prior(train, method="optimize_gs")


def test_optimize_gs_does_not_lower_gold_standard():
    _, responses, train = simulate()
    a_mom, b_mom = ig.fit_gamma_prior(train, method="moments")
    a_opt, b_opt = ig.fit_gamma_prior(train, method="optimize_gs", responses=responses)
    gs_mom = ig.bayesian_gold_standard_log_likelihood(responses, a_mom, b_mom)
    gs_opt = ig.bayesian_gold_standard_log_likelihood(responses, a_opt, b_opt)
    assert np.all(gs_opt >= gs_mom - 1e-6)


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        ig.fit_gamma_prior(np.ones((5, 2)), method="nonsense")


def test_shape_checks():
    with pytest.raises(ValueError):
        ig.null_log_likelihood(np.zeros((10, 3)), 1.0, 1.0)  # missing repeats axis
    with pytest.raises(ValueError):
        ig.model_log_likelihood(np.zeros((10, 4, 3)), np.ones((10, 2)))  # wrong neuron count


def test_leave_one_out_update():
    responses = np.array([[0, 0, 0, 0, 1]])[:, :, None]  # 1 frame, 5 repeats, 1 neuron
    a_prime, b_prime = ig.update_gamma_prior(np.array([1.2]), np.array([0.6]), responses)
    np.testing.assert_allclose(a_prime[0, :, 0], [2.2, 2.2, 2.2, 2.2, 1.2])  # held-out count removed
    np.testing.assert_allclose(b_prime, [4.6])


def test_gold_standard_finite_where_point_estimate_fails():
    # Slide example: other repeats 0, 0, 0, 0 and one held-out spike -> P(1) ~ 0.17, not 0
    lp = ig.log_posterior_predictive(1, 1.2, 4.6)
    np.testing.assert_allclose(np.exp(lp), 0.169, atol=0.002)


def test_ninga_reference_points():
    rates, responses, train = simulate(n_frames=500, n_repeats=20)
    a, b = ig.fit_gamma_prior(train)
    perfect, _ = ig.ninga(responses, rates, a, b)
    constant, _ = ig.ninga(responses, np.tile(responses.mean(axis=(0, 1)), (rates.shape[0], 1)), a, b)
    noisy, _ = ig.ninga(responses, rates * np.exp(np.random.default_rng(1).normal(0, 0.2, rates.shape)), a, b)
    assert np.all(np.abs(perfect - 1) < 0.15)  # close to 1 (slightly above with finite repeats)
    assert np.all(constant < 0.1)  # ignoring the stimulus is no better than the null
    assert np.all((noisy > 0) & (noisy < perfect))


def test_ninga_return_shapes():
    rates, responses, train = simulate()
    a, b = ig.fit_gamma_prior(train)
    ig_values, gap = ig.ninga(responses, rates, a, b)
    assert ig_values.shape == gap.shape == (3,)
    assert np.all(gap > 0)
