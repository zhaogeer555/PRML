import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

sigma = 0.25

x_train = np.sort(rng.uniform(-1, 1, 40))
y_train = (
    np.sin(2 * np.pi * x_train)
    + rng.normal(0, sigma, 40)
)

x_test = rng.uniform(-1, 1, 1000)
y_test = (
    np.sin(2 * np.pi * x_test)
    + rng.normal(0, sigma, 1000)
)

print(x_train.shape)
print(y_train.shape)