import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# 1. Load the dataset
iris = load_iris()
data = pd.DataFrame(iris.data, columns=iris.feature_names)
data['target'] = iris.target  # Fixed typo: 'targer' -> 'target'

print("First five rows of the dataset:\n")
print(data.head())

# 2. Split into features and target
x = data.drop('target', axis=1)  # Fixed typo: 'targer' -> 'target'
y = data['target']

# 3. Train-Test Split (Fixed unpacking order)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

# 4. Initialize and train the model
clf = DecisionTreeClassifier(criterion='entropy', random_state=42)
clf.fit(x_train, y_train)

# 5. Make predictions
y_pred = clf.predict(x_test)

# 6. Evaluation metrics
print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))

# 7. Plot the tree
plt.figure(figsize=(12, 8))
plot_tree(clf, filled=True, feature_names=iris.feature_names, class_names=list(iris.target_names))
plt.title("Decision Tree Classifier - Iris Dataset")
plt.show()
