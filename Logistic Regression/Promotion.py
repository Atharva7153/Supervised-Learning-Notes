import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


data = {
    'Experience': [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
        11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        2, 4, 6, 8, 10, 12, 14, 16, 18, 20,
        3, 5, 7, 9, 11, 13, 15, 17, 19, 8,
        2, 4, 6, 9, 11, 13, 15, 17, 19, 5,
        1, 3, 6, 8, 10, 12, 14, 16, 18, 20
    ],

    'PerformanceScore': [
        4, 5, 6, 7, 8, 9, 7, 8, 9, 10,
        6, 8, 9, 10, 9, 8, 9, 10, 7, 8,
        4, 5, 7, 8, 9, 9, 8, 10, 10, 9,
        5, 6, 7, 9, 8, 9, 10, 10, 9, 7,
        4, 6, 8, 9, 9, 10, 10, 9, 9, 7,
        3, 4, 6, 7, 8, 9, 9, 9, 10, 10
    ],

    'TrainingHours': [
        12, 20, 25, 30, 40, 50, 35, 60, 70, 80,
        45, 60, 75, 80, 85, 90, 95, 100, 70, 65,
        10, 15, 20, 25, 35, 45, 55, 60, 65, 70,
        25, 30, 40, 55, 60, 65, 75, 85, 90, 50,
        20, 25, 35, 40, 45, 55, 65, 75, 85, 30,
        10, 15, 20, 25, 30, 35, 45, 50, 60, 70
    ],

    'EducationLevel': [
        1, 1, 2, 2, 2, 3, 2, 3, 3, 3,
        2, 3, 3, 3, 3, 3, 3, 3, 2, 2,
        1, 1, 2, 2, 3, 3, 3, 3, 3, 3,
        2, 2, 2, 3, 3, 3, 3, 3, 3, 2,
        1, 1, 2, 2, 3, 3, 3, 3, 3, 2,
        1, 1, 2, 2, 2, 3, 3, 3, 3, 3
    ],

    'PreviousPromotions': [
        0, 0, 0, 0, 1, 1, 0, 1, 1, 2,
        1, 2, 2, 3, 2, 3, 3, 3, 2, 1,
        0, 0, 0, 1, 1, 1, 2, 2, 3, 3,
        0, 0, 1, 1, 2, 2, 3, 3, 3, 1,
        0, 0, 0, 1, 1, 2, 2, 2, 3, 1,
        0, 0, 0, 1, 1, 2, 2, 3, 3, 3
    ],

    'Department': [
        1, 2, 3, 4, 1, 1, 3, 4, 2, 1,
        3, 1, 4, 2, 3, 1, 4, 2, 1, 3,
        2, 3, 4, 1, 1, 3, 4, 2, 1, 4,
        2, 1, 3, 4, 1, 2, 3, 4, 2, 1,
        3, 4, 1, 2, 3, 4, 1, 2, 3, 1,
        2, 3, 4, 1, 3, 2, 1, 4, 3, 1
    ],

    'WorkHours': [
        150, 160, 170, 180, 190, 200, 195, 210, 220, 230,
        200, 210, 220, 230, 240, 250, 245, 255, 235, 225,
        160, 165, 170, 175, 185, 195, 205, 215, 225, 235,
        180, 190, 200, 210, 220, 230, 240, 250, 245, 215,
        160, 170, 180, 190, 200, 210, 220, 230, 240, 185,
        150, 160, 170, 180, 190, 200, 210, 220, 230, 240
    ],

    'Promoted': [
        0, 0, 0, 0, 1, 1, 0, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 1, 1, 1, 1, 1, 1, 1
    ]
}



df = pd.DataFrame(data)

x = df[['Experience', 'PerformanceScore', 'TrainingHours', 'EducationLevel', 'PreviousPromotions', 'Department', 'WorkHours']]
y = df['Promoted']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))


new_employee = np.array([[8, 7, 35, 2, 1, 4, 190]])

prediction = model.predict(new_employee)

print("Prediction of Promotion:", prediction)