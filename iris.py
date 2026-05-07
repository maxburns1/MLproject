# The Iris dataset is referred to as a "toy dataset" because it has only 150 samples and four features.
# The dataset describes 50 samples for each of three Iris flower species—Iris setosa, Iris versicolor and Iris
# virginica.

# EXERCISE
# load the iris dataset and use classification
# to see if the expected and predicted species match up

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load the iris dataset
iris = load_iris()

# display the shape of the data, target and target_names
print("Data shape:", iris.data.shape)
print("Target shape:", iris.target.shape)
print("Target names:", iris.target_names)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, random_state=11, test_size=0.25
)

# Create and train the classifier
knn = KNeighborsClassifier()
knn.fit(X_train, y_train)

# Make predictions
predicted = knn.predict(X_test)
expected = y_test

# display the first 10 predicted and expected results using
# the species names not the number (using target_names)
predicted_names = [iris.target_names[i] for i in predicted[:10]]
expected_names = [iris.target_names[i] for i in expected[:10]]

print("\nFirst 10 Predicted species:", predicted_names)
print("First 10 Expected species: ", expected_names)

# display the values that the model got wrong
wrong = [(iris.target_names[p], iris.target_names[e])
         for (p, e) in zip(predicted, expected) if p != e]
print("\nWrong predictions (predicted, expected):", wrong)
print("Number wrong:", len(wrong))
print("Accuracy: {:.2%}".format(knn.score(X_test, y_test)))

# visualize the data using the confusion matrix
cm = confusion_matrix(y_true=expected, y_pred=predicted)
print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.xlabel('Predicted')
plt.ylabel('Expected')
plt.title('Iris Classification Confusion Matrix')
plt.tight_layout()
plt.savefig('/home/claude/iris_confusion_matrix.png', dpi=80)
plt.show()
print("\nConfusion matrix saved!")