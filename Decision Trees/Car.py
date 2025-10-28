import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn import tree
import matplotlib.pyplot as plt

data = {
    'Age': [
        22, 25, 47, 52, 46, 56, 55, 60,
        21, 23, 24, 26, 28, 30, 32, 34,
        36, 38, 40, 42, 44, 45, 48, 50,
        51, 53, 54, 57, 58, 59, 61, 62,
        63, 64, 27, 29, 33, 35, 37, 39
    ],
    
    'Income': [
        25000, 40000, 50000, 52000, 50000, 60000, 58000, 62000,
        27000, 29000, 31000, 33000, 35000, 37000, 39000, 41000,
        43000, 45000, 47000, 49000, 51000, 53000, 55000, 57000,
        59000, 61000, 63000, 65000, 67000, 69000, 71000, 73000,
        75000, 77000, 30000, 34000, 36000, 38000, 42000, 46000
    ],
    
    'Buy': [
        0, 0, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 0, 0, 0, 0, 0, 1
    ]
}



df = pd.DataFrame(data)

X = df[['Age', 'Income']]
y = df['Buy']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = DecisionTreeClassifier( criterion='entropy', random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Predictions:", y_pred)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


plt.figure(figsize=(10,6))
tree.plot_tree(model, feature_names=['Age', 'Income'], class_names=['Not Buy', 'Buy'], filled=True)
plt.title("Decision Tree for Car Purchase Prediction")
plt.show()


new_data = np.array([[30, 45000]])
predicted_class = model.predict(new_data)
print("Predicted class for new data [30, 45000]:", predicted_class)


print("Feature Importances:", model.feature_importances_)