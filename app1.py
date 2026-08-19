import streamlit as st
import pandas as pd
import pickle


with open('rf_model.pkl', 'rb') as file:
    model = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

with open('columns.pkl', 'rb') as file:
    expected_columns = pickle.load(file)

st.set_page_config(page_title="Smartwatch Price Predictor", page_icon="⌚")
st.title("⌚ Smartwatch Price Predictor App")
st.write("Enter the specifications of your preferred smartwatch and find out its predicted price!")

st.sidebar.header("Input Smartwatch Specifications")

original_price = st.sidebar.number_input("Original Price", min_value=0.0, value=15000.0)
discount = st.sidebar.slider("Discount Percentage (%)", min_value=0.0, max_value=100.0, value=50.0)
rating = st.sidebar.slider("Rating (Out of 5)", min_value=1.0, max_value=5.0, value=4.2)
num_ratings = st.sidebar.number_input("Number OF Ratings", min_value=0, value=1000)
battery_life = st.sidebar.slider("Battery Life (Days)", min_value=1.0, max_value=30.0, value=7.0)

brand = st.sidebar.selectbox("Brand", ["fire-boltt", "boat", "noise", "apple", "samsung", "garmin"])
touchscreen = st.sidebar.selectbox("Touchscreen", ["Yes", "No"])
bluetooth = st.sidebar.selectbox("Bluetooth", ["Yes", "No"])
strap_material = st.sidebar.selectbox("Strap Material", ["Silicon", "Leather", "Metal", "Nylon"])
display_size = st.sidebar.selectbox("Display Size", ["1.4 inches", "1.7 inches", "1.8 inches", "1.9 inches"])
dial_shape = st.sidebar.selectbox("Dial Shape", ["Square", "Circle", "Rectangle", "Unknown"])

if st.button(" (Predict Price)"):
    
    user_data = {
        'Brand': [brand],
        'Original Price': [original_price],
        'Discount Percentage': [discount],
        'Rating': [rating],
        'Number OF Ratings': [num_ratings],
        'Strap Material': [strap_material],
        'Touchscreen': [touchscreen],
        'Battery Life (Days)': [battery_life],
        'Bluetooth': [bluetooth],
        'Display Size': [display_size],
        'Dial Shape': [dial_shape],
        'Weight': ['Unknown'],         
        'Strap Color': ['Unknown']     
    }
    

    input_df = pd.DataFrame(user_data)
    
    
    input_encoded = pd.get_dummies(input_df)
    input_reindexed = input_encoded.reindex(columns=expected_columns, fill_value=0)
    input_scaled = scaler.transform(input_reindexed)
    
   
    prediction = model.predict(input_scaled)
    
 
    st.success(f"The predicted price of the watch is: **{prediction[0]:,.2f} Taka**")
    st.balloons()