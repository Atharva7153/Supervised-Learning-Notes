

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = {
    'offer': [3,1,0,2,0,1,4,0,1,2,0,1,3,2],
    'win':   [2,1,0,0,0,1,3,0,1,0,0,0,1,1],
    'click': [1,1,0,2,0,0,2,0,1,1,0,0,1,2],
    'Spam':  [1,1,0,1,0,0,1,0,0,1,0,0,1,1]
}

df = pd.DataFrame(data)


X = df[['offer', 'win', 'click']]
y = df['Spam']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


model = MultinomialNB(alpha=1.0)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


new_message = [[2, 1, 1]]   # offer=2, win=1, click=1
pred = model.predict(new_message)
print("\nPrediction for new message:", "Spam" if pred[0]==1 else "Not Spam")
