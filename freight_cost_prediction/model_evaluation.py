
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def train_and_evaluate_models(X_train, X_test, y_train, y_test):

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(random_state=42)
    }

    results = {}

    for name, model in models.items():

        # Train the model
        model.fit(X_train, y_train)

        # Make predictions
        preds = model.predict(X_test)

        # Evaluate performance
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        results[name] = {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "model": model
        }

    # Select the model with the lowest MAE
    best_model_name = min(
        results,
        key=lambda k: results[k]["mae"]
    )

    best_model = results[best_model_name]["model"]

    print("\n--- Model Evaluation Summary ---")

    for name, metrics in results.items():
        print(
            f"{name:18s} | "
            f"MAE: {metrics['mae']:.2f} | "
            f"RMSE: {metrics['rmse']:.2f} | "
            f"R2: {metrics['r2']:.4f}"
        )

    print(f"\nBest model selected: {best_model_name}")

    return best_model, best_model_name
