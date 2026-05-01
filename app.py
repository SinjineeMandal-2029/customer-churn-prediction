import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# page config
st.set_page_config(page_title="Churn Predictor", layout="centered")

# styling
st.markdown("""
<style>
.main {background-color: #f5f7fa;}
h1 {text-align: center; color: #2c3e50;}
.stButton>button {
    background-color: #4CAF50;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# load + preprocess
df = pd.read_csv("churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()
df = df.drop("customerID", axis=1)

df_encoded = pd.get_dummies(df, drop_first=True)
X = df_encoded.drop("Churn_Yes", axis=1)
y = df_encoded["Churn_Yes"]

# train model
model = RandomForestClassifier()
model.fit(X, y)

# UI
st.title("Customer Churn Prediction")
st.write("Predict whether a customer is likely to leave")

with st.container():
    st.subheader("Enter Customer Details")

    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.number_input("Monthly Charges", 0.0, 200.0, 50.0)
    total = st.number_input("Total Charges", 0.0, 10000.0, 500.0)

    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

# input
input_dict = {
    "tenure": tenure,
    "MonthlyCharges": monthly,
    "TotalCharges": total
}

input_data = pd.DataFrame([input_dict])
input_data = pd.get_dummies(input_data)
input_data = input_data.reindex(columns=X.columns, fill_value=0)

# prediction
if st.button("Predict"):
    result = model.predict(input_data)[0]
    if result == 1:
        st.markdown("Customer is likely to churn")
    else:
        st.markdown("Customer is likely to stay")