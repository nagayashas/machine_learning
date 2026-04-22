# import pandas as pd
# import statsmodels.api as sm

# file = pd.read_csv("housing_data.csv")
# # print(file.head())
# x = file.drop("price",axis=1)
# y = file["price"].dropna()
# x = pd.get_dummies(x,drop_first=True).astype(float).dropna()
# X = sm.add_constant(x)
# model = sm.OLS(y,X).fit()
# print(model.summary())

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error

# 1. Read dataset
df = pd.read_csv("housing_data.csv")

# 2. Convert categorical column into numeric form
# city is categorical, so we encode it
df = pd.get_dummies(df, columns=["city"], drop_first=True)

# 3. Split into input features (X) and target (y)
X = df.drop("price", axis=1)
y = df["price"]

# 4. Split into train and test data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Scale the data
# Ridge uses coefficient penalty, so scaling is important
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Apply Ridge Regression
# alpha is the regularization strength
ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)

# 7. Predict on test data
y_pred = ridge.predict(X_test_scaled)

# 8. Evaluate the model
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("Ridge Regression Results")
print("R2 Score:", r2)
print("RMSE:", rmse)

# 9. Show coefficients
print("\nCoefficients:")
for feature, coef in zip(X.columns, ridge.coef_):
    print(f"{feature}: {coef}")

# 10. Find best alpha using GridSearchCV
params = {"alpha": [0.01, 0.1, 1, 10, 100]}

grid = GridSearchCV(Ridge(), params, cv=5)
grid.fit(X_train_scaled, y_train)

print("\nBest alpha:", grid.best_params_["alpha"])

# 11. Train final ridge model with best alpha
best_ridge = Ridge(alpha=grid.best_params_["alpha"])
best_ridge.fit(X_train_scaled, y_train)

# 12. Predict again with best model
y_pred_best = best_ridge.predict(X_test_scaled)

r2_best = r2_score(y_test, y_pred_best)
rmse_best = np.sqrt(mean_squared_error(y_test, y_pred_best))

print("\nBest Ridge Regression Results")
print("R2 Score:", r2_best)
print("RMSE:", rmse_best)

# 13. Show final coefficients
print("\nFinal Coefficients after tuning alpha:")
for feature, coef in zip(X.columns, best_ridge.coef_):
    print(f"{feature}: {coef}")