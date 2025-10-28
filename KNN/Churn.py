import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = {
    "id": list(range(1, 41)),

    "callsPerDay": [
        5, 8, 15, 12, 7, 20, 6, 18, 10, 9,
        4, 14, 11, 19, 9, 13, 7, 16, 5, 15,
        22, 25, 30, 18, 20, 28, 23, 27, 10, 8,
        3, 6, 9, 11, 14, 17, 19, 21, 12, 24
    ],

    "monthlyBill": [
        400, 550, 1200, 900, 600, 1500, 500, 1300, 850, 700,
        300, 1000, 850, 1400, 700, 950, 550, 1250, 400, 1100,
        1600, 1800, 2200, 1300, 1450, 2000, 1550, 1900, 850, 600,
        450, 700, 950, 1100, 1300, 1400, 1550, 1750, 1200, 2100
    ],

    "Usage": [
        2, 5, 15, 10, 4, 20, 3, 18, 8, 6,
        1, 9, 7, 17, 6, 10, 3, 15, 2, 12,
        25, 28, 35, 20, 22, 30, 26, 32, 9, 5,
        4, 7, 10, 12, 15, 18, 21, 24, 13, 27
    ],

    # New Feature 1 — number of customer complaints per month
    "complaintsPerMonth": [
        2, 1, 0, 0, 3, 0, 1, 0, 0, 2,
        4, 0, 3, 0, 2, 0, 1, 0, 2, 0,
        0, 0, 0, 1, 0, 0, 1, 0, 2, 3,
        4, 2, 1, 0, 0, 0, 1, 0, 3, 0
    ],

    # New Feature 2 — number of months subscribed
    "contractMonths": [
        2, 5, 14, 10, 3, 20, 4, 19, 9, 7,
        1, 12, 8, 18, 5, 13, 3, 15, 2, 11,
        24, 28, 36, 19, 21, 30, 25, 32, 10, 8,
        6, 7, 9, 11, 13, 16, 18, 20, 12, 34
    ],

    # New Feature 3 — number of discount offers used
    "discountOffersUsed": [
        0, 1, 3, 2, 1, 4, 0, 3, 2, 1,
        0, 2, 1, 3, 0, 2, 1, 3, 0, 2,
        3, 4, 5, 2, 3, 5, 4, 4, 2, 1,
        1, 0, 2, 3, 3, 4, 4, 5, 2, 5
    ],

    # New Feature 4 — internet data usage (GB/month)
    "internetUsageGB": [
        10, 20, 80, 60, 25, 120, 15, 110, 50, 35,
        8, 70, 45, 100, 30, 55, 18, 95, 12, 65,
        140, 160, 220, 115, 130, 200, 145, 180, 50, 25,
        15, 30, 45, 60, 85, 100, 120, 150, 70, 210
    ],

    # Target
    "Churn": [
        'No', 'No', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'No',
        'No', 'Yes', 'No', 'Yes', 'No', 'Yes', 'No', 'Yes', 'No', 'Yes',
        'Yes', 'Yes', 'Yes', 'No', 'Yes', 'Yes', 'No', 'Yes', 'No', 'No',
        'No', 'No', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No', 'Yes'
    ]
}




df = pd.DataFrame(data)

X = df[['callsPerDay', 'monthlyBill', 'Usage']]
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = KNeighborsClassifier(n_neighbors=5)   # K = 3
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


new_customer = np.array([[11, 950, 9]])

new_customer_scaled = scaler.transform(new_customer)
prediction = model.predict(new_customer_scaled)
print("Will this customer churn?", prediction[0])



