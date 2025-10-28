# Step 1: Import libraries
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


data = {
    'Age': [22, 25, 28, 32, 35, 40, 45, 52, 48, 26],
    'Salary': [25000, 27000, 30000, 32000, 35000, 40000, 42000, 50000, 45000, 28000],
    'Purchased': [0, 0, 0, 1, 1, 1, 1, 1, 1, 0]
}

df = pd.DataFrame(data)


X = df[['Age', 'Salary']]
y = df['Purchased']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = GaussianNB()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


new_pred = model.predict([[30, 31000]])
print("\nPrediction for new person:", "Will Buy" if new_pred[0]==1 else "Will Not Buy")
