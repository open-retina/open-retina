import numpy as np
from scipy.stats import nbinom, poisson


def fit_gamma_prior(
        training_and_test,
        method='moments' ):

    if method == 'moments':
        # method of moments

        mean = np.mean(training_and_test, axis=0)
        var = np.var(training_and_test, axis=0)

        a = mean**2 / (var - mean)
        b = mean /  (var - mean)

        broken = var <= mean
        a[broken] = np.nan
        b[broken] = np.nan

    else:
        raise NotImplementedError(f"Method {method} not implemented")
        #Add Max Likelihood and optimising the gold standard here
    return a, b 

def update_gamma_prior(a, b, responses):
    if responses.ndim != 3:
        raise ValueError(f"Expected shape (frames, repeats, neurons), got {responses.shape}")

    a_prime = a + np.sum(responses, axis=1, keepdims= True)  - responses
    b_prime = b + responses.shape[1] - 1
    return a_prime, b_prime

def prob_posterior_predictive(y, a_prime, b_prime):
    n = a_prime
    p = b_prime / (b_prime + 1)
    pred = nbinom.logpmf(y, n, p)
    return pred

def null_log_likelihood(responses, a, b):
    if responses.ndim != 3:
        raise ValueError(f"Expected shape (frames, repeats, neurons), got {responses.shape}")
    
    pred = prob_posterior_predictive(responses, a, b)
    return np.mean(pred, axis=(0, 1))  # mean over frames and repeats

def bayesian_gold_standard_log_likelihood(responses, a, b):
    if responses.ndim != 3:
        raise ValueError(f"Expected shape (frames, repeats, neurons), got {responses.shape}")
    a_prime, b_prime = update_gamma_prior(a, b, responses)
    pred = prob_posterior_predictive(responses, a_prime, b_prime)
    return np.mean(pred, axis=(0, 1))  # mean over frames and repeats

def model_log_likelihood(responses, lam_pred):
    if responses.ndim != 3:
        raise ValueError(f"Expected shape (frames, repeats, neurons), got {responses.shape}")
    pred = poisson.logpmf(responses, lam_pred[:, None, :])
    return np.mean(pred, axis=(0, 1))  # mean over frames and repeats   

def ninga(responses, lam_pred, a, b):
    null = null_log_likelihood(responses, a, b)
    gold_standard = bayesian_gold_standard_log_likelihood(responses, a, b)
    model = model_log_likelihood(responses, lam_pred)
    gs_null_diff = gold_standard - null
    ig = (model - null) / (gs_null_diff)
    return ig, gs_null_diff