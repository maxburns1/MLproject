# Case Study: Multiple Linear Regression with the California Housing Dataset
#
# The California Housing dataset is bundled with scikit-learn.
# It has 20,640 samples (one per census block group) with 8 features each:
#   - MedInc      : median income (in tens of thousands)
#   - HouseAge    : median house age (max value is 52)
#   - AveRooms    : average number of rooms
#   - AveBedrms   : average number of bedrooms
#   - Population  : block population
#   - AveOccup    : average house occupancy
#   - Latitude    : house block latitude
#   - Longitude   : house block longitude
#
# Target: median house value in hundreds of thousands of dollars
#         (3.55 = $355,000, max value capped at 5.0 = $500,000)

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------- Load the dataset ---------
california = fetch_california_housing()

print("Data shape:    ", california.data.shape)
print("Target shape:  ", california.target.shape)
print("Feature names: ", california.feature_names)

# Put it in a pandas DataFrame so it's easier to look at
california_df = pd.DataFrame(california.data, columns=california.feature_names)
california_df['MedHouseValue'] = pd.Series(california.target)

print("\nFirst 5 rows:")
print(california_df.head())

print("\nSummary statistics:")
print(california_df.describe())

# Note about the $500,000 cap
capped = (california.target == 5.0).sum()
print(f"\nNote: {capped} samples ({capped/len(california.target):.1%}) are capped at $500,000.")
print("This may cause the model to under-predict for very expensive homes.")

# --------- Split into train/test sets ---------
X_train, X_test, y_train, y_test = train_test_split(
    california.data, california.target, random_state=11
)

print("\nTraining set shape:", X_train.shape)
print("Testing set shape: ", X_test.shape)

# --------- Train the model ---------
linear_regression = LinearRegression()
linear_regression.fit(X=X_train, y=y_train)

# --------- Show coefficients for each feature ---------
print("\nCoefficients (one per feature):")
for i, name in enumerate(california.feature_names):
    print(f"  {name:12s}: {linear_regression.coef_[i]:>10.4f}")
print(f"\nIntercept: {linear_regression.intercept_:.4f}")

# --------- Make predictions ---------
predicted = linear_regression.predict(X_test)
expected = y_test

# Show first 10 predictions vs expected, in actual dollar amounts
print("\nFirst 10 predictions vs expected values (in dollars):")
print(f"  {'Predicted':>12s}  {'Expected':>12s}  {'Difference':>12s}")
for p, e in zip(predicted[:10], expected[:10]):
    p_dollars = p * 100000
    e_dollars = e * 100000
    diff = p_dollars - e_dollars
    print(f"  ${p_dollars:>10,.0f}  ${e_dollars:>10,.0f}  ${diff:>+10,.0f}")

# --------- Evaluate the model ---------
r2 = metrics.r2_score(expected, predicted)
mse = metrics.mean_squared_error(expected, predicted)
rmse = np.sqrt(mse)
rmse_dollars = rmse * 100000  # convert back to actual dollars

print("\nModel Evaluation:")
print(f"  R² score:                {r2:.4f}")
print(f"  Mean Squared Error:      {mse:.4f}  (in units of $100,000^2)")
print(f"  Root Mean Squared Error: {rmse:.4f}  ({rmse_dollars:,.0f} dollars)")
print(f"\n  -> On average, predictions are off by about ${rmse_dollars:,.0f}")

# --------- Visualize: Expected vs Predicted (matplotlib only) ---------
plt.figure(figsize=(9, 9))

# Scatter plot, colored by predicted value (using matplotlib's 'cool' colormap)
plt.scatter(expected, predicted, c=predicted, cmap='cool', alpha=0.5, s=15)

# Set both axes to the same range so a perfect-prediction line makes sense
start = min(expected.min(), predicted.min())
end = max(expected.max(), predicted.max())
plt.xlim(start, end)
plt.ylim(start, end)

# Draw the "perfect predictions" line
plt.plot([start, end], [start, end], 'k--', lw=2, label='Perfect prediction')

plt.xlabel('Expected Median House Value ($100,000s)')
plt.ylabel('Predicted Median House Value ($100,000s)')
plt.title('California Housing: Expected vs Predicted')
plt.legend()
plt.colorbar(label='Predicted value')
plt.tight_layout()
plt.savefig('california_housing_results.png', dpi=80)
plt.show()

print("\nDone! Plot saved as 'california_housing_results.png'")