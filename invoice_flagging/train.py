
import os
import joblib

from data_preprocessing import (
    load_invoice_data,
    apply_labels,
    split_and_scale_data
)

from modeling_evaluation import train_and_evaluate


# Database path
DB_PATH = "../data/inventory.db"
# Model output directory
MODEL_DIR = "models"


def main():

    # 1. Load invoice data
    print("Loading invoice data...")
    df = load_invoice_data(DB_PATH)

    # 2. Apply risk labels
    print("Applying invoice risk labels...")
    df = apply_labels(df)

    # 3. Select features
    features = [
    "Invoice_Quantity",
    "Invoice_Dollars",
    "Freight",
    "Total_Item_Quantity",
    "Total_Item_Dollars"
    ]

    # 4. Split and scale data
    print("Splitting and scaling data...")
    (
        X_train,
        X_test,
        y_train,
        y_test,
        X_train_scaled,
        X_test_scaled,
        scaler
    ) = split_and_scale_data(
        df,
        features
    )

    # 5. Train and evaluate model
    print("Training Random Forest model...")

    best_model, accuracy, report = train_and_evaluate(
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        scaler=scaler
    )

    # 6. Create models directory
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 7. Save model and scaler
    joblib.dump(
        best_model,
        os.path.join(MODEL_DIR, "predict_flag_invoice.pkl")
    )

    joblib.dump(
        scaler,
        os.path.join(MODEL_DIR, "scaler.pkl")
    )

    print("\nModel training completed!")
    print(f"Accuracy: {accuracy:.4f}")
    print("Model and scaler saved successfully.")


if __name__ == "__main__":
    main()
