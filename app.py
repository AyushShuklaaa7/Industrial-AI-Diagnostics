import streamlit as st
import pickle
import pandas as pd
import numpy as np

# 1. Load the AI Engine and Scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# 2. Design the Web App UI
st.set_page_config(page_title="Industrial AI Dashboard", page_icon="⚙️", layout="centered")

st.title("🏭 Predictive Maintenance Dashboard")
st.markdown("---")
st.write("Adjust the machine parameters below. The AI will analyze the thermodynamics and mechanical strain to predict if the machine is about to fail.")

# 3. Create the Operator Sliders
col1, col2 = st.columns(2)

with col1:
    air_temp = st.slider("Air Temperature [K]", min_value=290.0, max_value=310.0, value=300.0, step=0.1)
    process_temp = st.slider("Process Temperature [K]", min_value=300.0, max_value=320.0, value=310.0, step=0.1)
    rpm = st.slider("Rotational Speed [rpm]", min_value=1100, max_value=2900, value=1500, step=10)

with col2:
    torque = st.slider("Torque [Nm]", min_value=10.0, max_value=75.0, value=40.0, step=0.5)
    tool_wear = st.slider("Tool Wear [min]", min_value=0, max_value=250, value=100, step=1)

# 4. The Prediction Engine
if st.button("🔍 Run Hardware Diagnostics", use_container_width=True):
    with st.spinner("Analyzing sensor telemetry..."):
        
        # Package the inputs exactly how the AI was trained
        input_data = pd.DataFrame([[air_temp, process_temp, rpm, torque, tool_wear]], 
                                  columns=['Air temperature [K]', 'Process temperature [K]', 
                                           'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]'])
        
        # Scale the data using the saved scaler
        scaled_data = scaler.transform(input_data)
        
        # Make the prediction
        prediction = model.predict(scaled_data)
        probability = model.predict_proba(scaled_data)
        
        st.markdown("### Diagnostic Result:")
        
        # Display the result once
        if prediction[0] == 1:
            st.error("🚨 **CRITICAL WARNING:** Machine Failure Imminent! Shutdown recommended.")
        else:
            st.success("✅ **STATUS:** Normal Operation. All parameters within safe limits.")
            
        # Display the confidence for debugging
        st.write(f"Confidence score: {probability[0][1]*100:.2f}% chance of failure")
