import streamlit as st
import pandas as pd
import numpy as np
import joblib  # to load your ML model

# Load your trained model (you will save your model as model.pkl)
model = joblib.load("model.pkl")

st.title("🏡 House Price Prediction App")
st.write("Enter the details below to predict the house price.")

# ---- Input Fields ----
lot_area = st.number_input("Lot Area (sq ft)", 100, 50000, 5000)
year_built = st.number_input("Year Built", 1800, 2024, 2000)
overall_qual = st.slider("Overall Quality (1–10)", 1, 10, 5)
overall_cond = st.slider("Overall Condition (1–10)", 1, 10, 5)
gr_liv_area = st.number_input("Living Area (sq ft)", 100, 6000, 1500)
garage_cars = st.slider("Garage Cars", 0, 4, 2)
total_bsmt_sf = st.number_input("Basement Area (sq ft)", 0, 3000, 800)

neighborhood = st.selectbox(
    "Neighborhood",
    ["CollgCr", "Veenker", "Crawfor", "NoRidge", "Mitchel", "Somerst", "NWAmes",
     "OldTown", "BrkSide", "Sawyer", "NridgHt", "NAmes", "SawyerW", "IDOTRR"]
)

# ---- Create input dataframe ----
input_data = pd.DataFrame({
    "LotArea": [lot_area],
    "YearBuilt": [year_built],
    "OverallQual": [overall_qual],
    "OverallCond": [overall_cond],
    "GrLivArea": [gr_liv_area],
    "GarageCars": [garage_cars],
    "TotalBsmtSF": [total_bsmt_sf],
    "Neighborhood": [neighborhood]
})

# One-hot encode categorical features
input_data = pd.get_dummies(input_data)

# Align with model training columns
model_columns = joblib.load("model_columns.pkl")  # you save this during training
input_data = input_data.reindex(columns=model_columns, fill_value=0)

# ---- Predict ----
if st.button("Predict Price"):
    prediction = model.predict(input_data)[0]
    st.success(f"Estimated House Price: ₹{int(prediction):,}")
