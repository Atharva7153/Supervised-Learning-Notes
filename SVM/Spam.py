import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


data = {
    'word_count': [
        50, 10, 300, 20, 15, 500, 80, 120, 35, 5,
        400, 25, 60, 40, 250, 70, 150, 30, 450, 18,
        90, 12, 280, 22, 16, 520, 85, 115, 38, 8,
        380, 27, 65, 42, 260, 68, 130, 28, 470, 14,
        95, 11, 290, 24, 19, 510, 88, 110, 32, 9,
        410, 26, 62, 43, 255, 72, 140, 29, 460, 17
    ],
    'num_links': [
        5, 0, 10, 0, 1, 8, 3, 6, 2, 0,
        7, 1, 0, 2, 5, 4, 3, 0, 9, 1,
        5, 0, 11, 0, 2, 7, 3, 6, 1, 0,
        8, 1, 0, 3, 6, 4, 4, 0, 8, 1,
        6, 0, 9, 0, 2, 9, 2, 5, 1, 0,
        10, 2, 0, 3, 7, 5, 4, 0, 9, 1
    ],
    'contains_offer': [
        1, 0, 1, 0, 0, 1, 1, 1, 0, 0,
        1, 0, 0, 0, 1, 1, 1, 0, 1, 0,
        1, 0, 1, 0, 0, 1, 1, 1, 0, 0,
        1, 0, 0, 0, 1, 1, 1, 0, 1, 0,
        1, 0, 1, 0, 0, 1, 1, 1, 0, 0,
        1, 0, 0, 0, 1, 1, 1, 0, 1, 0
    ],
    'contains_money': [
        1, 0, 1, 0, 0, 1, 1, 1, 0, 0,
        1, 0, 0, 0, 1, 1, 1, 0, 1, 0,
        1, 0, 1, 0, 0, 1, 1, 1, 0, 0,
        1, 0, 0, 0, 1, 1, 1, 0, 1, 0,
        1, 0, 1, 0, 0, 1, 1, 1, 0, 0,
        1, 0, 0, 0, 1, 1, 1, 0, 1, 0
    ],
    'spam': [
        1, 0, 1, 0, 0, 1, 1, 1, 0, 0,
        1, 0, 0, 0, 1, 1, 1, 0, 1, 0,
        1, 0, 1, 0, 0, 1, 1, 1, 0, 0,
        1, 0, 0, 0, 1, 1, 1, 0, 1, 0,
        1, 0, 1, 0, 0, 1, 1, 1, 0, 0,
        1, 0, 0, 0, 1, 1, 1, 0, 1, 0
    ]
}



df = pd.DataFrame(data)

X = df[['word_count', 'num_links', 'contains_offer', 'contains_money']]
y = df['spam']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = SVC(kernel='rbf', gamma='scale', C=1.0)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

new_data = np.array([[70, 3, 1, 1]]) 

prediction = model.predict(new_data)  
print("Prediction for new email (1=Spam, 0=Not Spam):", prediction[0])