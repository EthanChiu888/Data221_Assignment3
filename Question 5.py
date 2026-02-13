import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load data
kidney_data = pd.read_csv("kidney_disease.csv")

# Create X and y
X = kidney_data.drop("classification", axis=1)
y = kidney_data["classification"]

# Train/test split\
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42
)

k_values = [1, 3, 5, 7, 9]
results = []

for k in k_values:
    knn_model = KNeighborsClassifier(n_neighbors=k)
    knn_model.fit(X_train, y_train)
    y_predict = knn_model.predict(X_test)
    acc = accuracy_score(y_test, y_predict)
    results.append((k, acc))

# Table for k vs accuracy

results_table = pd.DataFrame(results, columns=["k", "test_accuracy"])
print(results_table)

# Identify best k
best_row = results_table.loc[results_table["test_accuracy"].idxmax()]
best_k = int(best_row["k"])
best_acc = float(best_row["test_accuracy"])

print(f"Best k: {best_k}")
print(f"Best accuracy: {best_acc}")

# How changing k affects the behavior of the model
# Changing the k affects how flexible the KNN model will be. When k is small, the model will look at very few neighbors so it becomes very sensitive to small changes as this can cause overfitting, because the model may memorize specific training points instead of learning general patterns because of the fewer k values.
# When k is large the model averages over many neighbors, which leads to smoother predictions and makes the data less sensitive to local patterns. This can lead to underfitting, because the model may fail to capture important differences between classes.


