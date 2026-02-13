import pandas as pd
from sklearn.model_selection import train_test_split

# Load the dataset
kidney_data = pd.read_csv("kidney_disease.csv")

# Feature matrix X = all column except the label column
X = kidney_data.drop("classification", axis=1)

# Label vector y = the classification column
y = kidney_data["classification"]

# 70 % training, 30% training,m fixed random_state for reproducibility
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42
)

# Why we should not train and test a model on the same data:
# We should not train and test a model on the same data because if we test on the same data we trained on, the model can memorize it and look unrealistically accurate
# This does not tell us how well the model will perform on new data and it can hide overfitting

# Purpose of the testing set:
# The testing set is used to evaluate the model on unseen data to estimate real-world performance
# It provides a fair check of how well the model generalizes beyond the training examples.