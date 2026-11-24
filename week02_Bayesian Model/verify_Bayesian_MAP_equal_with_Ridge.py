import numpy as np
import pandas as pd
from Bayesian_linear_regression import design_matrix
from Bayesian_linear_regression import m_N, beta_noise, degree, rng, sigma, alpha_prior, t_train, Phi
from sklearn.linear_model import Ridge

ridge = Ridge(
    alpha=alpha_prior / beta_noise,
    fit_intercept=False
)

ridge.fit(Phi, t_train)

print(
    "Maximum coefficient difference:",
    np.max(np.abs(ridge.coef_ - m_N))
)