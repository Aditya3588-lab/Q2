# Q2 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score

# Step 1: Enter dataset path
path = input("Enter Salary dataset path: ").strip().strip('"')

# Step 2: Read dataset
data = pd.read_csv(path)

print("\nSalary Dataset:")
print(data.head())

# Step 3: Select columns
X = data.iloc[:, 0:1].values
y = data.iloc[:, 1].values

# Step 4: Simple Linear Regression
linear_model = LinearRegression()
linear_model.fit(X, y)

linear_pred = linear_model.predict(X)

# Step 5: Polynomial Regression
poly = PolynomialFeatures(degree=4)
X_poly = poly.fit_transform(X)

poly_model = LinearRegression()
poly_model.fit(X_poly, y)

poly_pred = poly_model.predict(X_poly)

# Step 6: Calculate accuracy
linear_accuracy = r2_score(y, linear_pred)
poly_accuracy = r2_score(y, poly_pred)

print("\n----- MODEL ACCURACY -----")
print("Linear Regression R2 Score:", linear_accuracy)
print("Polynomial Regression R2 Score:", poly_accuracy)

if poly_accuracy > linear_accuracy:
    print("Polynomial Regression fits better.")
else:
    print("Linear Regression fits better.")

# Step 7: Predict salaries for Level 11 and 12
levels = np.array([[11], [12]])

linear_salary = linear_model.predict(levels)
poly_salary = poly_model.predict(poly.transform(levels))

print("\n----- SALARY PREDICTION -----")

print("Level 11 Linear Salary:", linear_salary[0])
print("Level 12 Linear Salary:", linear_salary[1])

print("Level 11 Polynomial Salary:", poly_salary[0])
print("Level 12 Polynomial Salary:", poly_salary[1])

# Step 8: Simple Linear Regression Graph
plt.figure(figsize=(8, 5))

plt.scatter(X, y, color='red', label='Actual Salary')
plt.plot(X, linear_pred, color='blue',
         label='Linear Regression')

plt.xlabel("Position Level")
plt.ylabel("Salary")
plt.title("Simple Linear Regression")
plt.legend()
plt.grid(True)
plt.show()

# Step 9: Polynomial Regression Graph
X_grid = np.arange(
    X.min(), 12.1, 0.1
).reshape(-1, 1)

plt.figure(figsize=(8, 5))

plt.scatter(X, y, color='red', label='Actual Salary')

plt.plot(
    X_grid,
    poly_model.predict(poly.transform(X_grid)),
    color='blue',
    label='Polynomial Regression'
)

plt.xlabel("Position Level")
plt.ylabel("Salary")
plt.title("Polynomial Regression")
plt.legend()
plt.grid(True)
plt.show()

print("\nProgram executed successfully.")
