import numpy as np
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


