
import streamlit as st
import pandas as pd
import numpy as np

from inference.predict_freight import predict_freight_cost
from inference.predict_invoice_flag import predict_invoice_flag


# Page configuration
st.set_page_config(
    page_title="Vendor Invoice Intelligence Portal",
    page_icon="📊",
    layout="wide"
)

# Header
st.title("Vendor Invoice Intelligence Portal")

st.markdown(
    """
    An intelligent system for predicting freight costs
    and identifying potentially risky vendor invoices.
    """
)

st.divider()

# Sidebar navigation
st.sidebar.title("Navigation")

module = st.sidebar.radio(
    "Select Module",
    ["Freight Cost Prediction", "Invoice Risk Flagging"]
)


# -----------------------------------------
# MODULE 1: FREIGHT COST PREDICTION
# -----------------------------------------

if module == "Freight Cost Prediction":

    st.header("Freight Cost Prediction")

    st.write(
        "Enter purchase quantity and invoice amount "
        "to estimate the freight cost."
    )

    with st.form("freight_form"):

        quantity = st.number_input(
            "Quantity",
            min_value=1,
            value=100
        )

        dollars = st.number_input(
            "Invoice Dollars",
            min_value=1.0,
            value=500.0
        )

        submit = st.form_submit_button("Predict Freight Cost")

    if submit:

        input_data = {
            "Dollars": [dollars]
        }

        result = predict_freight_cost(input_data)

        predicted_freight = result["Predicted_Freight"].iloc[0]

        st.success(
            f"Predicted Freight Cost: ${predicted_freight:.2f}"
        )


# -----------------------------------------
# MODULE 2: INVOICE RISK FLAGGING
# -----------------------------------------

elif module == "Invoice Risk Flagging":

    st.header("Invoice Risk Flagging")

    st.write(
        "Enter invoice and purchase order details "
        "to identify invoices requiring manual review."
    )

    with st.form("invoice_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            invoice_quantity = st.number_input(
                "Invoice Quantity",
                min_value=0,
                value=100
            )

            invoice_dollars = st.number_input(
                "Invoice Dollars",
                min_value=0.0,
                value=1500.0
            )

        with col2:
            freight = st.number_input(
                "Freight",
                min_value=0.0,
                value=25.0
            )

            total_item_quantity = st.number_input(
                "Total Item Quantity",
                min_value=0,
                value=100
            )

        with col3:
            total_item_dollars = st.number_input(
                "Total Item Dollars",
                min_value=0.0,
                value=1400.0
            )

        submit = st.form_submit_button("Check Invoice Risk")

    if submit:

        input_data = {
            "Invoice_Quantity": invoice_quantity,
            "Invoice_Dollars": invoice_dollars,
            "Freight": freight,
            "Total_Item_Quantity": total_item_quantity,
            "Total_Item_Dollars": total_item_dollars
        }

        result = predict_invoice_flag(input_data)

        is_flagged = result["Predicted_Flag"].iloc[0]

        if is_flagged == 1:
            st.error("Invoice Flagged: Manual Approval Required")
        else:
            st.success("Invoice Safe for Auto-Approval")


st.divider()

st.caption("Vendor Invoice Intelligence Portal")
