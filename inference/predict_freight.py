
import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "freight_cost_prediction",
    "models",
    "predict_freight_model.pkl"
)

# Load model
model = joblib.load(MODEL_PATH)


def predict_freight_cost(input_data):

    # Keep only the feature used during model training
    input_df = pd.DataFrame(input_data)

    input_df = input_df[["Dollars"]]

    # Predict freight cost
    predictions = model.predict(input_df)

    # Return predictions
    input_df["Predicted_Freight"] = predictions.round(2)

    return input_df


if __name__ == "__main__":

    sample_data = {
        "Dollars": [500, 1200, 2500]
    }

    results = predict_freight_cost(sample_data)

    print("\nFreight Cost Predictions:")
    print(results)
