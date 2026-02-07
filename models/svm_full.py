# Imports libraries
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# Model runner function (FULL feature set)
def run(X_train_full, X_test_full, y_train, y_test):
    """
    Train + evaluate Linear SVM using FULL feature set.
    Returns a dict of metrics for easy comparison.
    """

    # Building the model
    model = LinearSVC(random_state=42, max_iter=5000)

    # Training
    model.fit(X_train_full, y_train)

    # Predicting
    y_pred = model.predict(X_test_full)

    # Computing metrics
    results = {
        "algorithm": "Linear SVM",
        "feature_set": "full",
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_w": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall_w": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_w": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    return results