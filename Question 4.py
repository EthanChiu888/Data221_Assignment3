import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Load data + build X and y
kidney_data = pd.read_csv("kidney_disease.csv")

X = kidney_data.drop("classification", axis=1)
y = kidney_data["classification"]

# Split into train (70%) and test (30%) with fixed random_state
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42
)

# Train KNN (k=5)
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)

# Predict on Test data
y_predict = knn_model.predict(X_test)

# Confusion matrix (fixed variable name)
confusion_matrix = confusion_matrix(y_test, y_predict)

# Metrics
accuracy = accuracy_score(y_test, y_predict)
precision = precision_score(y_test, y_predict)
recall = recall_score(y_test, y_predict)
f1 = f1_score(y_test, y_predict)

# Print results
print(f"Confusion Matrix: {confusion_matrix}" )
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")
# In kidney disease prediction:
# A True positive occurs when the model correctly predicts that the patient has kidney disease.
# A True Negative occurs when the model correctly predicts that the patient  does not have kidney disease
# A False Positive occurs when the model predicts kidney disease for a  healthy patient which could lead to unnecessary medical tests.
# A False Negative occurs when the model predicts no disease for a patient who actually has the disease, this can be dangerous because treatment could be delayed.
# Why accuracy alone may not be enough to evaluate a classification model:
# Since accuracy only calculates the overall percentage of accurate predictions without taking into account the kinds of errors being made, it might not be sufficient to assess a classification model on its own. A model can attain high accuracy by consistently predicting the majority class if there is a class imbalance, where one class is significantly more prevalent than the other.
# Which metric is most important if missing a kidney disease case is very serious, and why:
# Recall/Sensitivity is the most important metric missing if a kidney disease case gets very serious because recall measures how many actual kidney disease cases the model correctly identifies. A higher recall number means the model is catching most true disease cases and minimizing false negatives. False negatives are dangerous because they can delay treatment.
