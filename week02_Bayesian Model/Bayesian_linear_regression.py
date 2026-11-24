import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

n = 30
sigma = 0.2

x_train = np.sort(rng.uniform(0, 1, n))
t_train = np.sin(2 * np.pi * x_train) + rng.normal(
    0, sigma, n
)

degree = 5

def design_matrix(x, degree):
    return np.vander(x, N=degree + 1, increasing=True)

Phi = design_matrix(x_train, degree)

print("Phi shape:", Phi.shape)

alpha_prior = 2.0
beta_noise = 1 / sigma**2

M = Phi.shape[1]
A = alpha_prior * np.eye(M) + beta_noise * Phi.T @ Phi

S_N = np.linalg.solve(A, np.eye(M))
m_N = beta_noise * np.linalg.solve(
    A, Phi.T @ t_train
)

print("Posterior mean:", m_N)
print("Posterior covariance shape:", S_N.shape)

x_grid = np.linspace(0, 1, 300)
Phi_grid = design_matrix(x_grid, degree)

pred_mean = Phi_grid @ m_N

latent_var = np.einsum(
    "ij,jk,ik->i",
    Phi_grid, S_N, Phi_grid
)

pred_var = 1 / beta_noise + latent_var

pred_std = np.sqrt(np.maximum(pred_var, 0))

lower = pred_mean - 1.96 * pred_std
upper = pred_mean + 1.96 * pred_std

plt.figure(figsize=(8, 5))
plt.scatter(x_train, t_train, s=20, label="train data", zorder=3)
plt.plot(x_grid, pred_mean, 'b-', label="posterior mean")
plt.fill_between(x_grid, lower, upper, color='b', alpha=0.2,
                 label="95% predictive")
plt.plot(x_grid, np.sin(2*np.pi*x_grid), 'k--', alpha=0.6, label="true")
plt.legend(); plt.xlabel("x"); plt.ylabel("t"); plt.tight_layout()
plt.show()