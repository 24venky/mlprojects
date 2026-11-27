import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
 
data = {
    "hours_studied": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "marks_obtained": [10, 20, 33, 44, 55, 66, 77, 88, 99, 100],
}
df = pd.DataFrame(data)
print("dataset:\n", df)

x = df[["hours_studied"]]
y = df[["marks_obtained"]]

 
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=1
)

 
model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print("\n intercept :", model.intercept_)
print("\n coefficient:", model.coef_)

 
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("\n mean squared error", mse)
print("R squared value:", r2)

 
result = pd.DataFrame(
    {"actual": y_test.values.flatten(), "predicted": y_pred.flatten()}
)
print("\n actual vs prediction results:\n", result)

 
plt.scatter(x, y, color="blue", label="Actual Data")   
plt.plot(x, model.predict(x), color="red", linewidth=2, label="Regression line")   
plt.xlabel("hours studied")
plt.ylabel("marks obtained")
plt.title("simple linear regression example")
plt.legend()
plt.show()
