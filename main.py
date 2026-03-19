"""Example: Train XGBoost models on sklearn sample datasets."""

from sklearn.datasets import load_breast_cancer, load_diabetes
from xgboost_model import XGBoostClassifier, XGBoostRegressor


def run_classification():
    print("=" * 60)
    print("XGBoost Classification — Breast Cancer Dataset")
    print("=" * 60)
    data = load_breast_cancer()
    clf = XGBoostClassifier(n_estimators=150, max_depth=4, learning_rate=0.1)
    results = clf.train(data.data, data.target)
    print(f"Accuracy: {results['accuracy']:.4f}\n")
    print(results["report"])
    importances = clf.feature_importance()
    top_features = sorted(zip(data.feature_names, importances),
                          key=lambda x: x[1], reverse=True)[:5]
    print("Top 5 features:")
    for name, score in top_features:
        print(f"  {name}: {score:.4f}")


def run_regression():
    print("\n" + "=" * 60)
    print("XGBoost Regression — Diabetes Dataset")
    print("=" * 60)
    data = load_diabetes()
    reg = XGBoostRegressor(n_estimators=200, max_depth=3, learning_rate=0.05)
    results = reg.train(data.data, data.target)
    print(f"RMSE: {results['rmse']:.4f}")
    importances = reg.feature_importance()
    top_features = sorted(zip(data.feature_names, importances),
                          key=lambda x: x[1], reverse=True)[:5]
    print("\nTop 5 features:")
    for name, score in top_features:
        print(f"  {name}: {score:.4f}")


if __name__ == "__main__":
    run_classification()
    run_regression()
