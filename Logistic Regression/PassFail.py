import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report



data = {
    'hours' : [2,3,4,5,6,7,8,9],
    'pass' : [0,0,0,1,1,1,1,1]
}

df = pd.DataFrame(data)

x = df[['hours']]
y = df['pass']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

model = LogisticRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)
y_prob = model.predict_proba(x_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

new_hour = np.array([[4.5]])
prediction = model.predict(new_hour)
probability = model.predict_proba(new_hour)

print("Prediction for 4.5 hours:", prediction)
print("Probability of passing for 4.5 hours:", probability)