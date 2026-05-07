''' Using the Diabetes dataset that is in scikit-learn, answer the questions below and create a scatterplot
graph with a regression line '''

import matplotlib.pylab as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn import datasets

# Load the diabetes dataset
diabetes = datasets.load_diabetes()

# how many samples and How many features?
print("Number of samples:", diabetes.data.shape[0])   # 442
print("Number of features:", diabetes.data.shape[1])  # 10

# What does feature s6 represent?
# s6 represents "glu" - blood sugar level (blood glucose level)

# Use BMI (column index 2) as the feature for regression
X = diabetes.data[:, np.newaxis, 2]
y = diabetes.target

model = LinearRegression()
model.fit(X, y)

# print out the coefficient
print("Coefficient:", model.coef_)        # [949.43526038]

# print out the intercept
print("Intercept:", model.intercept_)     # 152.13348416289617

# create a scatterplot with regression line
plt.scatter(X, y, color='blue', alpha=0.5)
plt.plot(X, model.predict(X), color='red', linewidth=2)
plt.xlabel('BMI (normalized)')
plt.ylabel('Disease Progression')
plt.title('Diabetes Dataset: BMI vs Disease Progression')
plt.show()