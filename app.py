import base64
import json
import numpy as np
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉")


def set_bg_from_local(image_path: str):
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    ext = image_path.split(".")[-1].lower()
    mime = "image/png" if ext == "png" else "image/jpeg"
    st.markdown(
        f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background-image: linear-gradient(rgba(14, 17, 23, 0.78), rgba(14, 17, 23, 0.78)),
                              url("data:{mime};base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        [data-testid="stHeader"] {{
            background: rgba(0, 0, 0, 0);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
set_bg_from_local("bg.jpg")

# Optional: Uncomment and paste a direct image URL if you want a background image
# set_bg_from_url("https://example.com/your-background.jpg")

# Load model and expected feature columns
model = tf.keras.models.load_model("churn_model.keras")
with open("feature_columns.json", "r") as f:
    feature_cols = list(json.load(f).values())

st.title("📉 Customer Churn Predictor")
st.write("Enter customer account details to estimate cancellation risk.")

# User Inputs
tenure = st.slider("🗓️ Tenure (Months)", 1, 72, 12)
monthly_charges = st.number_input("💵 Monthly Charges ($)", 18.0, 120.0, 70.0)
total_charges = st.number_input("🧾 Total Charges ($)", 18.0, 9000.0, float(tenure * monthly_charges))
contract = st.selectbox("📄 Contract Type", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("🌐 Internet Service", ["DSL", "Fiber optic", "No"])

if st.button("🔮 Predict Churn Risk"):
    # Build input row matching training columns
    input_data = {col: 0.0 for col in feature_cols}
    input_data["tenure"] = tenure
    input_data["MonthlyCharges"] = monthly_charges
    input_data["TotalCharges"] = total_charges

    if f"Contract_{contract}" in input_data:
        input_data[f"Contract_{contract}"] = 1.0
    if f"InternetService_{internet}" in input_data:
        input_data[f"InternetService_{internet}"] = 1.0

    X_input = np.array([list(input_data.values())], dtype="float32")

    # Predict raw logit and apply sigmoid to get probability
    logit = model.predict(X_input, verbose=0)
    prob = float(tf.nn.sigmoid(logit).numpy()[0][0])

    st.subheader(f"📊 Churn Probability: {prob:.1%}")
    if prob >= 0.5:
        st.error("🚨 High Risk: Recommend proactive retention offer.")
    else:
        st.success("✅ Low Risk: Customer is likely to stay.")