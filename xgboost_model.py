"""XGBoost model wrapper for classification and regression tasks."""

import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, classification_report


class XGBoostClassifier:
    """XGBoost classifier with sensible defaults and easy train/evaluate API."""

    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.3,
                 objective="binary:logistic", random_state=42, **kwargs):
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "objective": objective,
            "random_state": random_state,
            "eval_metric": "logloss",
            "use_label_encoder": False,
            **kwargs,
        }
        self.model = xgb.XGBClassifier(**self.params)

    def train(self, X, y, test_size=0.2):
        """Split data, train model, and return evaluation metrics."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.params["random_state"]
        )
        self.model.fit(X_train, y_train,
                       eval_set=[(X_test, y_test)], verbose=False)
        preds = self.model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        report = classification_report(y_test, preds)
        return {"accuracy": acc, "report": report, "predictions": preds,
                "X_test": X_test, "y_test": y_test}

    def predict(self, X):
        return self.model.predict(X)

    def feature_importance(self):
        return self.model.feature_importances_


class XGBoostRegressor:
    """XGBoost regressor with sensible defaults and easy train/evaluate API."""

    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.3,
                 objective="reg:squarederror", random_state=42, **kwargs):
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "objective": objective,
            "random_state": random_state,
            **kwargs,
        }
        self.model = xgb.XGBRegressor(**self.params)

    def train(self, X, y, test_size=0.2):
        """Split data, train model, and return evaluation metrics."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.params["random_state"]
        )
        self.model.fit(X_train, y_train,
                       eval_set=[(X_test, y_test)], verbose=False)
        preds = self.model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        return {"rmse": rmse, "predictions": preds,
                "X_test": X_test, "y_test": y_test}

    def predict(self, X):
        return self.model.predict(X)

    def feature_importance(self):
        return self.model.feature_importances_
