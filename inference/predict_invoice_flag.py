
import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "invoice_flagging",
    "models",
    "predict_flag_invoice.pkl"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "invoice_flagging",
    "models",
    "scaler.pkl"
)

# Load model and scaler
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Exact five features used during training
FEATURES = [
    "Invoice_Quantity",
    "Invoice_Dollars",
    "Freight",
    "Total_Item_Quantity",
    "Total_Item_Dollars"
]


def predict_invoice_flag(input_data):

    input_df = pd.DataFrame([input_data])

    # Ensure correct feature names and order
    input_df = input_df[FEATURES]

    # Scale input features
    input_scaled = scaler.transform(input_df)

    # Predict invoice risk
    prediction = model.predict(input_scaled)

    input_df["Predicted_Flag"] = prediction.astype(int)

    return input_df


if __name__ == "__main__":

    sample_data = {
        "Invoice_Quantity": 100,
        "Invoice_Dollars": 1500,
        "Freight": 25,
        "Total_Item_Quantity": 100,
        "Total_Item_Dollars": 1400
    }

    result = predict_invoice_flag(sample_data)

    print("\nInvoice Risk Prediction:")
    print(result)
