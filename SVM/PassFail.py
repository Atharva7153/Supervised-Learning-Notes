import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Create handmade dataset
data = {
    'Study_Hours': [
        1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 8, 8, 9, 9, 10, 10,
        1, 2, 3, 3, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 4, 7, 2, 9, 5, 8, 6
    ],
    'Sleep_Hours': [
        9, 8, 6, 7, 5, 6, 6, 5, 7, 5, 4, 7, 3, 8, 2, 9,
        8, 7, 6, 8, 5, 5, 7, 6, 8, 5, 6, 4, 8, 3, 7, 2, 9, 6, 4, 9, 3, 7, 5, 6
    ],
    'Result': [
        'Fail', 'Fail', 'Pass', 'Pass', 'Pass', 'Pass', 'Pass', 'Fail', 
        'Fail', 'Fail', 'Fail', 'Pass', 'Fail', 'Pass', 'Fail', 'Pass',
        'Fail', 'Fail', 'Pass', 'Pass', 'Pass', 'Pass', 'Pass', 'Fail',
        'Fail', 'Pass', 'Pass', 'Pass', 'Fail', 'Pass', 'Pass', 'Pass', 
        'Pass', 'Fail', 'Pass', 'Fail', 'Pass', 'Pass', 'Pass', 'Pass'
    ]
}


df = pd.DataFrame(data)
df['Result'] = df['Result'].map({'Fail': 0, 'Pass': 1})

X = df[['Study_Hours', 'Sleep_Hours']]
y = df['Result']

# 2. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 3. Train non-linear SVM
model = SVC(kernel='rbf', gamma='scale', C=1.0)
model.fit(X_train, y_train)

# 4. Predict & evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 5. Visualize
X_values = X.values
y_values = y.values
x_min, x_max = X_values[:,0].min() - 1, X_values[:,0].max() + 1
y_min, y_max = X_values[:,1].min() - 1, X_values[:,1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, cmap='coolwarm', alpha=0.3)
plt.scatter(X_values[:,0], X_values[:,1], c=y_values, cmap='coolwarm', edgecolors='k')
plt.title("SVM with RBF Kernel (Non-linear Decision Boundary)")
plt.xlabel("Study Hours")
plt.ylabel("Sleep Hours")
plt.show()

# 6. Predict for new data
new_data = np.array([[6, 6]])
prediction = model.predict(new_data)
print("\nNew Data Prediction:", "Pass" if prediction[0] == 1 else "Fail")
