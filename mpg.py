# Multiple Linear Regression with the Auto MPG dataset from Hugging Face
#
# Features in the dataset:
#   - mpg          (target - miles per gallon)
#   - cylinders
#   - displacement
#   - horsepower   (DIRTY - has '?' for missing values, stored as strings)
#   - weight
#   - acceleration
#   - model year
#   - origin       (categorical - skip)
#   - car name     (categorical - skip)
#
# Before running this, make sure you've installed datasets:
#   pip install datasets

from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# --------- Load the dataset from Hugging Face ---------
dataset = load_dataset("scikit-learn/auto-mpg", split="train")

# Convert to a regular dictionary so it's easier to work with
data_dict = dataset.to_dict()

# See what features (keys) are in the dataset
print("Features in dataset:", list(data_dict.keys()))
print("\nFirst few values of each feature:")
for key in data_dict:
    print(f"  {key}: {data_dict[key][:3]}")

# --------- Set up target (Y) and training data (X) ---------
# Target = mpg (what we're predicting)
y = data_dict['mpg']

# Number of rows in the dataset
num_rows = len(y)
print(f"\nTotal rows: {num_rows}")

# Build the X training data list
# We want: cylinders, displacement, horsepower, weight, acceleration, model year
# We skip: origin, car name (categorical), and mpg (that's the target)
x = []

for i in range(num_rows):
    # Handle the dirty horsepower value ('?' for missing data)
    # Convert numbers stored as strings to integers, use 0 for missing
    horsepower_raw = data_dict['horsepower'][i]
    if horsepower_raw != '?':
        horsepower = int(horsepower_raw)
    else:
        horsepower = 0

    # Build the row
    row = [
        data_dict['cylinders'][i],
        data_dict['displacement'][i],
        horsepower,
        data_dict['weight'][i],
        data_dict['acceleration'][i],
        data_dict['model year'][i]   # note: feature name has a space, not underscore
    ]
    x.append(row)

# Print the first 3 rows to verify
print("\nFirst 3 rows of training data:")
for row in x[:3]:
    print(" ", row)

# --------- Visualize: weight vs MPG (expected negative correlation) ---------
weights = [row[3] for row in x]   # weight is the 4th item (index 3)

plt.figure(figsize=(8, 6))
plt.scatter(weights, y, alpha=0.4)
plt.xlabel('Weight')
plt.ylabel('MPG')
plt.title('Car Weight vs MPG')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('mpg_weight_scatter.png', dpi=80)
plt.show()

# --------- Train/test split ---------
X_train, X_test, y_train, y_test = train_test_split(
    x, y, random_state=11
)

print(f"\nTraining set size: {len(X_train)}")
print(f"Testing set size:  {len(X_test)}")

# --------- Train the model ---------
lr = LinearRegression()
lr.fit(X_train, y_train)

# Show coefficients for each feature
feature_names = ['cylinders', 'displacement', 'horsepower',
                 'weight', 'acceleration', 'model year']
print("\nCoefficients:")
for name, coef in zip(feature_names, lr.coef_):
    print(f"  {name:14s}: {coef:>10.4f}")
print(f"\nIntercept: {lr.intercept_:.4f}")

# --------- Make predictions ---------
predicted = lr.predict(X_test)
expected = y_test

# Show a few predictions side-by-side with actual values
print("\nSample predictions (first 10):")
print(f"  {'Predicted':>10s}  {'Actual':>10s}  {'Difference':>12s}")
for p, e in zip(predicted[:10], expected[:10]):
    print(f"  {p:>10.2f}  {e:>10.2f}  {p-e:>+12.2f}")

# --------- Visualize: Expected vs Predicted ---------
plt.figure(figsize=(9, 9))
plt.scatter(expected, predicted, c=predicted, cmap='cool', alpha=0.6)

start = min(min(expected), min(predicted))
end = max(max(expected), max(predicted))
plt.xlim(start, end)
plt.ylim(start, end)
plt.plot([start, end], [start, end], 'k--', lw=2, label='Perfect prediction')

plt.xlabel('Expected MPG')
plt.ylabel('Predicted MPG')
plt.title('Auto MPG: Expected vs Predicted')
plt.legend()
plt.colorbar(label='Predicted MPG')
plt.tight_layout()
plt.savefig('mpg_results.png', dpi=80)
plt.show()

print("\nDone! Plots saved.")