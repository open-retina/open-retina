"""Normalized information gain (NInGa) with a Bayesian gold standard.

Implements the evaluation metric of Lurz et al. (2023), "Bayesian oracle for bounding
information gain in neural encoding models" (ICLR), for spike counts with Poisson noise
and a conjugate Gamma prior:

    NInGa = (L_model - L_null) / (L_GS - L_null)

    L_null   log-likelihood of a model that ignores the stimulus: every count is scored
             with the prior predictive NB(a, b / (b + 1)).
    L_model  log-likelihood of the counts under Poisson(predicted rate).
    L_GS     Bayesian gold standard: each repeat is scored with the leave-one-out
             posterior predictive, built from the prior and the other n - 1 repeats
             of the same stimulus.

0 means "no better than the null", 1 means "as good as the gold standard".

Conventions
-----------
    counts     (samples, neurons)          counts used to fit the prior, e.g. training
                                           responses with all bins pooled
    responses  (frames, repeats, neurons)  test counts: n repeats of each frame / image
    lam_pred   (frames, neurons)           model-predicted rate, in counts per bin
    a, b       (neurons,)                  Gamma prior, shape a and rate b (mean a / b)

All log-likelihoods are in nats, averaged over frames and repeats (per neuron).
Divide by np.log(2) for bits.

Caveats
-------
- Counts must be integers in the same bin size the model predicts. NInGa depends on the
  bin size: finer bins give sparser counts and a more biased gold standard.
- With few repeats the gold standard is too low, so NInGa is too high (it can exceed 1).
  Compare models only at the same bin size and number of repeats.
- Neurons whose counts vary less than Poisson (variance <= mean) get no Gamma prior
  (NaN), and their NInGa is NaN.
- method="optimize_gs" fits the prior on the test repeats themselves (as in Lurz et al., 2023),
  so the gold standard is tuned on the data it scores and can be slightly optimistic.
  "moments" and "ml" use only the counts passed in (the training responses).
"""

from typing import Literal

import numpy as np
from jaxtyping import Float, Shaped
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import nbinom, poisson

PriorMethod = Literal["moments", "ml", "optimize_gs"]
PRIOR_METHODS: tuple[str, ...] = ("moments", "ml", "optimize_gs")


def _check_responses(responses: np.ndarray) -> None:
    if responses.ndim != 3:
        raise ValueError(f"Expected responses of shape (frames, repeats, neurons), got {responses.shape}")
    if responses.shape[1] < 2:
        raise ValueError("Need at least 2 repeats per frame for a leave-one-out gold standard")


# ---------------------------------------------------------------------------
# Fitting the Gamma prior
# ---------------------------------------------------------------------------
def _fit_moments(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Method of moments: NB(a, b/(b+1)) gets the same mean and variance as the counts."""
    mean = counts.mean(axis=0)
    var = counts.var(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = mean**2 / (var - mean)
        b = mean / (var - mean)
    # A Gamma-Poisson mixture always has var > mean; otherwise no prior fits.
    broken = var <= mean
    a[broken] = np.nan
    b[broken] = np.nan
    return a, b


def _nb_negloglik_profile(log_a: float, y: np.ndarray, mean: float) -> float:
    """
    Negative NB log-likelihood of counts y for a given log(a).

    For a fixed a, the best b is a / mean (so the NB has the right mean),
    which reduces the fit to a one-dimensional search over a.
    """
    a = np.exp(log_a)
    b = a / mean
    return -np.sum(nbinom.logpmf(y, a, b / (b + 1)))


def _fit_ml(counts: np.ndarray, log_a_bounds: tuple[float, float] = (-8.0, 12.0)) -> tuple[np.ndarray, np.ndarray]:
    """Maximum likelihood (empirical Bayes): the prior predictive NB is fitted to the counts."""
    n_neurons = counts.shape[1]
    a = np.full(n_neurons, np.nan)
    b = np.full(n_neurons, np.nan)
    for c in range(n_neurons):
        y = counts[:, c]
        mean, var = y.mean(), y.var()
        if mean <= 0 or var <= mean:  # the optimum would be a -> infinity (pure Poisson)
            continue
        res = minimize_scalar(_nb_negloglik_profile, bounds=log_a_bounds, args=(y, mean), method="bounded")
        a[c] = np.exp(res.x)
        b[c] = a[c] / mean
    return a, b


def _gold_standard_one_neuron(r: np.ndarray, a: float, b: float) -> float:
    """Mean leave-one-out NB log-likelihood for one neuron; r has shape (frames, repeats)."""
    a_prime = a + r.sum(axis=1, keepdims=True) - r
    b_prime = b + r.shape[1] - 1
    return np.mean(nbinom.logpmf(r, a_prime, b_prime / (b_prime + 1)))


def _fit_optimize_gs(responses: np.ndarray, a_start: np.ndarray, b_start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Lurz et al. (2023): choose a, b to maximise the leave-one-out gold standard itself.

    Searched over log(a) and log(prior mean), starting from another fit (a_start, b_start).
    """
    n_neurons = responses.shape[2]
    a = np.full(n_neurons, np.nan)
    b = np.full(n_neurons, np.nan)
    for c in range(n_neurons):
        if not (np.isfinite(a_start[c]) and np.isfinite(b_start[c])):
            continue
        r = responses[:, :, c]

        def negloglik(x, r=r):
            a_c = np.exp(x[0])
            mean_c = np.exp(x[1])
            return -_gold_standard_one_neuron(r, a_c, a_c / mean_c)

        x0 = [np.log(a_start[c]), np.log(a_start[c] / b_start[c])]
        res = minimize(negloglik, x0, method="Nelder-Mead")
        a[c] = np.exp(res.x[0])
        b[c] = a[c] / np.exp(res.x[1])
    return a, b


def fit_gamma_prior(
    counts: Shaped[np.ndarray, "samples neurons"],
    method: PriorMethod = "moments",
    responses: Shaped[np.ndarray, "frames repeats neurons"] | None = None,
) -> tuple[Float[np.ndarray, " neurons"], Float[np.ndarray, " neurons"]]:
    """
    Fit a Gamma(a, b) prior over firing rates, one per neuron.

    The prior describes which rates are plausible for a neuron across all stimuli.
    Its predictive, NB(a, b / (b + 1)), is the null model, and it is the starting
    belief that the gold standard updates with the other repeats.

    Args:
        counts: spike counts used for the fit, shape (samples, neurons). Use the
            training responses (all bins pooled), in the same bin size as the test data.
        method: how to fit a and b.
            "moments": match the mean and variance of the counts (closed form, fast).
            "ml": maximise the likelihood of the counts under NB(a, b / (b + 1)).
            "optimize_gs": maximise the leave-one-out gold standard on `responses`
                (Lurz et al. 2023), starting from the "moments" fit. Note that the prior
                is then tuned on the same repeats the gold standard scores.
        responses: test counts of shape (frames, repeats, neurons). Only needed for
            method="optimize_gs".

    Returns:
        a, b: prior shape and rate, each of shape (neurons,). NaN for neurons whose
            counts are not over-dispersed (variance <= mean); no Gamma prior fits them.
    """
    counts = np.asarray(counts)
    if counts.ndim != 2:
        raise ValueError(f"Expected counts of shape (samples, neurons), got {counts.shape}")
    if method not in PRIOR_METHODS:
        raise ValueError(f"Unknown method {method!r}; choose one of {PRIOR_METHODS}")

    if method == "moments":
        return _fit_moments(counts)
    if method == "ml":
        return _fit_ml(counts)

    if responses is None:
        raise ValueError('method="optimize_gs" needs the test `responses` (frames, repeats, neurons)')
    responses = np.asarray(responses)
    _check_responses(responses)
    a_start, b_start = _fit_moments(counts)
    return _fit_optimize_gs(responses, a_start, b_start)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def update_gamma_prior(
    a: Float[np.ndarray, " neurons"],
    b: Float[np.ndarray, " neurons"],
    responses: Shaped[np.ndarray, "frames repeats neurons"],
) -> tuple[Float[np.ndarray, "frames repeats neurons"], Float[np.ndarray, " neurons"]]:
    """
    Leave-one-out Gamma posterior for every held-out repeat.

    For each frame, repeat and neuron, the prior Gamma(a, b) is updated with the
    *other* n - 1 repeats of that frame (the held-out count is subtracted from the sum).

    Args:
        a, b: prior shape and rate, shape (neurons,).
        responses: test counts, shape (frames, repeats, neurons).

    Returns:
        a_prime: posterior shape, shape (frames, repeats, neurons).
        b_prime: posterior rate b + n - 1, shape (neurons,), broadcastable to a_prime.
    """
    _check_responses(responses)
    a_prime = a + np.sum(responses, axis=1, keepdims=True) - responses
    b_prime = b + responses.shape[1] - 1
    return a_prime, b_prime


def log_posterior_predictive(
    y: Shaped[np.ndarray, "..."] | int,
    a_prime: Float[np.ndarray, "..."] | float,
    b_prime: Float[np.ndarray, "..."] | float,
) -> Float[np.ndarray, "..."]:
    """
    Log-probability of counts y under the Gamma-Poisson predictive NB(a', b' / (b' + 1)).

    This is the Poisson averaged over all rates the Gamma(a', b') belief considers
    plausible, so it includes both the Poisson noise and the uncertainty about the rate.
    With the prior (a, b) instead of a posterior it is the null model.

    Args:
        y: counts, any shape broadcastable with a_prime and b_prime.
        a_prime, b_prime: Gamma shape and rate.

    Returns:
        Log-probabilities in nats, same shape as the broadcast inputs.
    """
    p = b_prime / (b_prime + 1)
    return nbinom.logpmf(y, a_prime, p)


# ---------------------------------------------------------------------------
# The three log-likelihoods and NInGa
# ---------------------------------------------------------------------------
def null_log_likelihood(
    responses: Shaped[np.ndarray, "frames repeats neurons"],
    a: Float[np.ndarray, " neurons"],
    b: Float[np.ndarray, " neurons"],
) -> Float[np.ndarray, " neurons"]:
    """
    Floor: score every count with the prior predictive, ignoring the stimulus.

    Args:
        responses: test counts, shape (frames, repeats, neurons).
        a, b: prior shape and rate, shape (neurons,).

    Returns:
        Mean log-likelihood per neuron (nats per bin), shape (neurons,).
    """
    _check_responses(responses)
    pred = log_posterior_predictive(responses, a, b)
    return np.mean(pred, axis=(0, 1))  # mean over frames and repeats


def bayesian_gold_standard_log_likelihood(
    responses: Shaped[np.ndarray, "frames repeats neurons"],
    a: Float[np.ndarray, " neurons"],
    b: Float[np.ndarray, " neurons"],
) -> Float[np.ndarray, " neurons"]:
    """
    Ceiling: score each repeat with the leave-one-out posterior predictive.

    Each held-out count is predicted from the prior plus the other n - 1 repeats of the
    same frame. Unlike the point-estimate (jackknife) oracle, this never gives log(0):
    a frame whose other repeats are all zero still leaves some probability for a spike.

    Args:
        responses: test counts, shape (frames, repeats, neurons).
        a, b: prior shape and rate, shape (neurons,).

    Returns:
        Mean log-likelihood per neuron (nats per bin), shape (neurons,).
    """
    a_prime, b_prime = update_gamma_prior(a, b, responses)
    pred = log_posterior_predictive(responses, a_prime, b_prime)
    return np.mean(pred, axis=(0, 1))  # mean over frames and repeats


def model_log_likelihood(
    responses: Shaped[np.ndarray, "frames repeats neurons"],
    lam_pred: Float[np.ndarray, "frames neurons"],
) -> Float[np.ndarray, " neurons"]:
    """
    Score the counts under Poisson(lam_pred), the model's predicted rate.

    Args:
        responses: test counts, shape (frames, repeats, neurons).
        lam_pred: predicted rate in counts per bin (same bin size as responses),
            shape (frames, neurons). Must be > 0 wherever a count is > 0.

    Returns:
        Mean log-likelihood per neuron (nats per bin), shape (neurons,).
    """
    _check_responses(responses)
    lam_pred = np.asarray(lam_pred)
    expected = (responses.shape[0], responses.shape[2])
    if lam_pred.shape != expected:
        raise ValueError(f"Expected lam_pred of shape (frames, neurons) = {expected}, got {lam_pred.shape}")
    pred = poisson.logpmf(responses, lam_pred[:, None, :])
    return np.mean(pred, axis=(0, 1))  # mean over frames and repeats


def ninga(
    responses: Shaped[np.ndarray, "frames repeats neurons"],
    lam_pred: Float[np.ndarray, "frames neurons"],
    a: Float[np.ndarray, " neurons"],
    b: Float[np.ndarray, " neurons"],
) -> tuple[Float[np.ndarray, " neurons"], Float[np.ndarray, " neurons"]]:
    """
    Normalized information gain of a model, per neuron.

    NInGa = (L_model - L_null) / (L_GS - L_null): how far the model gets from the
    null (0) to the Bayesian gold standard (1).

    Args:
        responses: test counts, shape (frames, repeats, neurons).
        lam_pred: predicted rate in counts per bin, shape (frames, neurons).
        a, b: Gamma prior, shape (neurons,), e.g. from fit_gamma_prior on training counts.

    Returns:
        ig: NInGa per neuron, shape (neurons,). Can be < 0 (worse than the null) and
            > 1 (gold standard too low, e.g. few repeats or sparse counts).
        gs_null_diff: L_GS - L_null per neuron in nats per bin, shape (neurons,). Use it
            to select reliable neurons: a small gap makes NInGa unstable.
    """
    null = null_log_likelihood(responses, a, b)
    gold_standard = bayesian_gold_standard_log_likelihood(responses, a, b)
    model = model_log_likelihood(responses, lam_pred)
    gs_null_diff = gold_standard - null
    ig = (model - null) / gs_null_diff
    return ig, gs_null_diff
