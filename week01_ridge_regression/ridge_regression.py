import numpy as np
import pandas as pd

from sklearn.datasets import load_diabetes
from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_val_score,
    GridSearchCV
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

data = load_diabetes(as_frame=True, scaled=False)

X = data.data
y = data.target

print("X shape:", X.shape)
print("y shape:", y.shape)
print(X.describe().T)
print("Missing values:", X.isna().sum().sum())

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

cov = X_train.cov()

print("Covariance matrix:")
print(cov)

corr_matrix = X_train.corr()
print("Correlation matrix:")
print(corr_matrix.round(3))

ols = make_pipeline(
    StandardScaler(),
    LinearRegression()
)

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

ols_cv = -cross_val_score(
    ols,
    X_train,
    y_train,
    cv=cv,
    scoring="neg_root_mean_squared_error"
)

print(
    f"OLS CV RMSE: {ols_cv.mean():.3f} "
    f"+/- {ols_cv.std(ddof=1):.3f}"
)

ridge = make_pipeline(
    StandardScaler(),
    Ridge()
)

param_grid = {
    "ridge__alpha": np.logspace(-3, 3, 13)
}

search = GridSearchCV(
    estimator=ridge,
    param_grid=param_grid,
    scoring="neg_root_mean_squared_error",
    cv=cv,
    n_jobs=-1,
    refit=True
)

search.fit(X_train, y_train)

ridge_cv_rmse = -search.best_score_
ridge_cv_std = search.cv_results_["std_test_score"][search.best_index_]

print("Best alpha:", search.best_params_)
print(
    f"Ridge CV RMSE: {ridge_cv_rmse:.3f} "
    f"+/- {ridge_cv_std:.3f}"
)


ols.fit(X_train, y_train)

pred_ols = ols.predict(X_test)
pred_ridge = search.best_estimator_.predict(X_test)

def evaluate(y_true, y_pred, model_name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"\n{model_name}")
    print(f"RMSE: {rmse:.3f}")
    print(f"MAE:  {mae:.3f}")
    print(f"R2:   {r2:.3f}")


evaluate(y_test, pred_ols, "OLS")
evaluate(y_test, pred_ridge, "Ridge")



import matplotlib.pyplot as plt

plt.figure(figsize=(7, 6))
plt.scatter(y_test, pred_ridge)

lims = [
    min(y_test.min(), pred_ridge.min()),
    max(y_test.max(), pred_ridge.max())
]

plt.plot(lims, lims)
plt.xlabel("Actual values")
plt.ylabel("Predicted values")
plt.title("Ridge Regression: Actual vs Predicted")
plt.show()


from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV

# OLS
ols = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

ols.fit(X_train, y_train)

# Ridge
ridge_search = GridSearchCV(
    Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge())
    ]),
    param_grid={
        "model__alpha": [0.001, 0.01, 0.1, 1, 10, 100]
    },
    cv=5,
    scoring="neg_root_mean_squared_error",
    refit=True
)

ridge_search.fit(X_train, y_train)

# Retrieve fitted Ridge model
ridge = ridge_search.best_estimator_

# Compare coefficients
coef_comparison = pd.DataFrame({
    "OLS": ols.named_steps["model"].coef_,
    "Ridge": ridge.named_steps["model"].coef_
}, index=X_train.columns)

print(coef_comparison)