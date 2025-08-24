import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("hospital_admissions_rf_model.pkl")

# Upload test CSV
test_file = st.file_uploader("Upload test CSV", type=["csv"])
if test_file:
    test_data = pd.read_csv(test_file)
    
    # Drop target column if it exists
    X_test = test_data.drop(columns=['admissions_per_day'], errors='ignore')
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Add predictions to dataframe
    test_data['Predicted_Admissions'] = y_pred
    
    st.subheader("Prediction Results")
    st.dataframe(test_data)  # show all columns including predicted admissions
    
    # Show summary message
    avg_pred = y_pred.mean()
    st.markdown(f"⚠️ Predicted admissions next week: **{avg_pred:.0f} per day**. Possible increase in patients, be prepared!")
