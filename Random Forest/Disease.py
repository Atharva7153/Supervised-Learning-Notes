import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = {

    'age' : [22, 45, 50, 28, 60, 35, 42, 25],
    'Bmi' : [18.5, 27.8, 30.0, 21.4, 32.5, 23.0, 26.5, 20.1],
    'Blood_Pressure' : [110, 130, 140, 115, 150, 120, 125, 112],
    'Cholesterol' : [150, 180, 200, 160, 220, 170, 190, 155],
    "Glucose" : [85, 95, 120, 90, 130, 100, 105, 88],
    'Risk_Level' : ["low", "high", "high", "low", "high", "low", "high", "low"]

}


df = pd.DataFrame(data)


X = df[['age', "Bmi", "Blood_Pressure", "Cholesterol", "Glucose"]]
y = df["Risk_Level"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)



model = RandomForestClassifier(

    n_estimators=10,
    criterion='entropy'
)


model.fit(X_train, y_train)


y_pred = model.predict(X_test)
print("Predicted Values:", y_pred)
print("Actual Values : ", list(y_test))



print("Accuracy : ", accuracy_score(y_test, y_pred))
print("Classification Report : ", classification_report(y_test, y_pred))
print("Confusion Matrix : ", confusion_matrix(y_test, y_pred))


new_patient = [[40, 28.0, 135, 185, 110]]
prediction = model.predict(new_patient)
print("Risk Level of the new patient :", prediction[0])


importances = model.feature_importances_
print("Feature Importances :", importances)



import matplotlib.pyplot as plt

features = ['Age', 'BMI', 'Blood_Pressure', 'Cholesterol', 'Glucose']
importances = model.feature_importances_

plt.barh(features, importances)
plt.xlabel("Importance")
plt.title("Feature Importance in Disease Risk Classification")
plt.show()
