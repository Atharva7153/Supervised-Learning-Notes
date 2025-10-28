import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


data = {
    'Age': [22, 25, 47, 52, 46, 56, 23, 50, 48, 33],
    'Salary': [25000, 30000, 49000, 60000, 52000, 64000, 27000, 58000, 53000, 40000],
    'BuysCar': ['No', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'Yes', 'No']
}

df = pd.DataFrame(data)


X = df[['Age', 'Salary']]      
y = df['BuysCar']               


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = KNeighborsClassifier(n_neighbors=3)   # K = 3
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


new_person = np.array([[40, 50000]])  # Age 40, Salary 50k
new_person_scaled = scaler.transform(new_person)

prediction = model.predict(new_person_scaled)
print("Will this person buy a car?", prediction[0])





