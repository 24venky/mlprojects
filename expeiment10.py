import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import statsmodels.api as sm

data = pd.DataFrame({
    'experience': [1, 2, 3, 4, 5, 6, 7, 8],
    'age': [22, 23, 24, 35, 45, 34, 33, 37],
    'salary': [25000, 29000, 35000, 39000, 45000, 49000, 56000, 62000]
})

print("------dataset------")
print(data, "\n")

x = data[['experience', 'age']]
y = data['salary']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

print("------model evaluation------")
print("coefficients:", model.coef_)
print("Intercept :", model.intercept_)
print("mean squared error:", mean_squared_error(y_test, y_pred))
print("R2 score:", r2_score(y_test, y_pred), "\n")

result = pd.DataFrame({'actual': y_test, 'predicted': y_pred})
print("----------actual vs predicted------")
print(result, "\n")

x_sm = sm.add_constant(x)
model_sm = sm.OLS(y, x_sm).fit()
print("---------statsmodels summary -------")
print(model_sm.summary())
