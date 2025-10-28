import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


data = {
    'Age': [22, 25, 47, 52, 46, 56, 55, 60, 23, 34, 45, 43, 36, 50, 29],
    'Income': [25000, 40000, 60000, 80000, 72000, 85000, 90000, 95000, 30000, 52000, 61000, 58000, 55000, 79000, 41000],
    'Credit_Score': [500, 600, 700, 800, 750, 820, 830, 850, 560, 680, 720, 710, 690, 780, 640],
    'Buys_Car': ['No', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No', 'No', 'Yes', 'Yes', 'No', 'Yes', 'No']
}

df = pd.DataFrame(data)
print(df)



x = df[['Age', 'Income', 'Credit_Score']]
y = df['Buys_Car']


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

model = RandomForestClassifier(
    n_estimators=10,        
    criterion='entropy',     
    random_state=42
)

model.fit(x_train, y_train)

y_pred = model.predict(x_test)
print("Predicted Values:", y_pred)
print("Actual Values:", list(y_test))


print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))



new_person = [[30, 60000, 700]]
prediction = model.predict(new_person)
print("Will the person buy a car?:", prediction[0])


importances = model.feature_importances_
print("Feature Importances:", importances)