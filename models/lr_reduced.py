# Imports libraries
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# Model runner function (REDUCED feature set)
def run(X_train_reduced, X_test_reduced, y_train, y_test):
    """
    Train + evaluate Logistic Regression using REDUCED feature set.
    Returns a dict of metrics for easy comparison.
    """

    # Building the model
    model = LogisticRegression(max_iter=1000)

    # Training
    model.fit(X_train_reduced, y_train)

    # Predicting
    y_pred = model.predict(X_test_reduced)

    # Computing metrics
    results = {
        "algorithm": "Logistic Regression",
        "feature_set": "reduced",
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_w": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall_w": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_w": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    return results