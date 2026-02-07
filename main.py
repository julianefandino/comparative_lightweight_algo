import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

# Import model runners
from models.lr_full import run as lr_full
from models.lr_reduced import run as lr_reduced

from models.dt_full import run as dt_full
from models.dt_reduced import run as dt_reduced

from models.knn_full import run as knn_full
from models.knn_reduced import run as knn_reduced

from models.naive_full import run as naive_full
from models.naive_reduced import run as naive_reduced

from models.svm_full import run as svm_full
from models.svm_reduced import run as svm_reduced


def main():
    # ===================== CONFIG =====================
    K = 2                   
    MAIN_METRIC = "f1"     # "f1" or "accuracy"
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    # ==================================================

    # Load dataset
    data = load_wine()
    X = data.data
    y = data.target

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Feature scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Feature reduction
    selector = SelectKBest(score_func=f_classif, k=K)
    X_train_reduced = selector.fit_transform(X_train, y_train)
    X_test_reduced = selector.transform(X_test)

    # ===================== ONE RUN =====================
    results = []

    results.append(lr_full(X_train, X_test, y_train, y_test))
    results.append(lr_reduced(X_train_reduced, X_test_reduced, y_train, y_test))

    results.append(dt_full(X_train, X_test, y_train, y_test))
    results.append(dt_reduced(X_train_reduced, X_test_reduced, y_train, y_test))

    results.append(knn_full(X_train, X_test, y_train, y_test))
    results.append(knn_reduced(X_train_reduced, X_test_reduced, y_train, y_test))

    results.append(naive_full(X_train, X_test, y_train, y_test))
    results.append(naive_reduced(X_train_reduced, X_test_reduced, y_train, y_test))

    results.append(svm_full(X_train, X_test, y_train, y_test))
    results.append(svm_reduced(X_train_reduced, X_test_reduced, y_train, y_test))

    df = pd.DataFrame(results)

    # ===== Handle weighted metric names (*_w) =====
    rename_map = {}
    if "precision" not in df.columns and "precision_w" in df.columns:
        rename_map["precision_w"] = "precision"
    if "recall" not in df.columns and "recall_w" in df.columns:
        rename_map["recall_w"] = "recall"
    if "f1" not in df.columns and "f1_w" in df.columns:
        rename_map["f1_w"] = "f1"

    df = df.rename(columns=rename_map)

    # Label reduced properly
    reduced_label = f"reduced_k{K}"
    df["feature_set"] = df["feature_set"].replace({"reduced": reduced_label})

    # Order display
    algo_order = [
        "Logistic Regression",
        "Decision Tree",
        "KNN",
        "Naive Bayes",
        "Linear SVM",
    ]

    df["algorithm"] = pd.Categorical(df["algorithm"], categories=algo_order, ordered=True)
    df["feature_set"] = pd.Categorical(df["feature_set"], categories=["full", reduced_label], ordered=True)
    df = df.sort_values(by=["algorithm", "feature_set"])

    # ===================== PRINT RESULTS =====================
    print("\n================ MODEL PERFORMANCE COMPARISON ================\n")
    print(f"Reduced Feature Count (K): {K}\n")
    print(
        df.to_string(
            index=False,
            float_format="%.4f",
            col_space={"algorithm": 22, "feature_set": 12}
        )
    )
    print("\n=============================================================\n")

    # ===================== SUMMARY =====================
    reduced_df = df[df["feature_set"] == reduced_label]
    full_df = df[df["feature_set"] == "full"]

    # A) Best Reduced Performer
    best_reduced = reduced_df.sort_values(by=MAIN_METRIC, ascending=False).iloc[0]

    print("######################## OVERALL SUMMARY ########################\n")
    print("A) BEST REDUCED PERFORMER")
    print(
        f"- {best_reduced['algorithm']} achieved the highest {MAIN_METRIC.upper()} "
        f"using {reduced_label}\n"
        f"  Acc={best_reduced['accuracy']:.4f} | "
        f"Prec={best_reduced['precision']:.4f} | "
        f"Rec={best_reduced['recall']:.4f} | "
        f"F1={best_reduced['f1']:.4f}\n"
    )

    # B) Most Robust Algorithm
    robustness = full_df.merge(
        reduced_df,
        on="algorithm",
        suffixes=("_full", "_reduced")
    )

    robustness["drop"] = robustness[f"{MAIN_METRIC}_full"] - robustness[f"{MAIN_METRIC}_reduced"]
    most_robust = robustness.sort_values(by="drop").iloc[0]

    print("B) MOST ROBUST ALGORITHM (smallest performance drop)")
    print(
        f"- {most_robust['algorithm']}\n"
        f"  {MAIN_METRIC.upper()} Full={most_robust[f'{MAIN_METRIC}_full']:.4f} → "
        f"{MAIN_METRIC.upper()} Reduced={most_robust[f'{MAIN_METRIC}_reduced']:.4f}\n"
        f"  Drop={most_robust['drop']:.4f}\n"
    )
    print("#################################################################\n")

    # Save CSVs
    df.to_csv(f"results_summary_k{K}.csv", index=False)
    robustness.to_csv(f"robustness_summary_k{K}.csv", index=False)

    print(f"Results saved to results_summary_k{K}.csv")
    print(f"Robustness saved to robustness_summary_k{K}.csv")


if __name__ == "__main__":
    main()