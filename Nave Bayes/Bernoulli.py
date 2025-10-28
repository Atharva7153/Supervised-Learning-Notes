

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = {
    'Rainy':   [1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1],
    'Sunny':   [0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0],
    'Weekend': [1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0],
    'Go_Out':  [0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0]
}

df = pd.DataFrame(data)


X = df[['Rainy', 'Sunny', 'Weekend']]
y = df['Go_Out']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)


model = BernoulliNB()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


new_data = [[0, 1, 1]]
pred = model.predict(new_data)
print("\nPrediction:", "Will Go Out" if pred[0]==1 else "Will Stay Home")
