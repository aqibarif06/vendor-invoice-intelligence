
import os
import joblib

from data_preprocessing import (
    load_vendor_invoice_data,
    prepare_features,
    split_data
)

from model_evaluation import train_and_evaluate_models


DB_PATH = "../data/inventory.db"
MODEL_DIR = "models"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "predict_freight_model.pkl"
)


def main():

    # Create models directory if it doesn't exist
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Step 1: Load and preprocess data
    df = load_vendor_invoice_data(DB_PATH)

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    # Step 2: Train and evaluate models
    best_model, best_model_name = train_and_evaluate_models(
        X_train, X_test, y_train, y_test
    )

    # Step 3: Save the best model
    joblib.dump(best_model, MODEL_PATH)

    print(f"\nBest model saved: {best_model_name}")
    print(f"Model path: {MODEL_PATH}")


if __name__ == "__main__":
    main()
