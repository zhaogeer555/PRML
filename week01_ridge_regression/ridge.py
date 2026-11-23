
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


data = load_diabetes(as_frame=True, scaled=False)

X = data.data
y = data.target

    

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


alphas = np.logspace(-3, 4, 100)

coef_path = []

for alpha in alphas:
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha))
    ])

    model.fit(X_train, y_train)

    coef_path.append(
        model.named_steps["ridge"].coef_
    )

coef_path = pd.DataFrame(
    coef_path,
    index=alphas,
    columns=X_train.columns
)

plt.figure(figsize=(11, 6))

for col in coef_path.columns:
    plt.plot(coef_path.index, coef_path[col], label=col)

print(coef_path.columns)
for col in coef_path.columns:
    print(f"{col}: {(coef_path[col]).to_numpy()}")


plt.xscale("log")
plt.xlabel("Alpha")
plt.ylabel("Standardized Coefficient")
plt.title("Ridge Coefficient Paths")
plt.legend(ncol=2)
plt.grid(alpha=0.3)
plt.show()
