
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
import tensorflow as tf
import pickle

# Load model
model = tf.keras.models.load_model('model.h5')

# Load scaler
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Load label encoder
with open('label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

# Load one hot encoder
with open('onehotencoder.pkl', 'rb') as f:
    onehotencoder = pickle.load(f)


st.title("Customer Churn Prediction")

# User input

geography = st.selectbox(
    'Geography',
    onehotencoder.categories_[0]
)

gender = st.selectbox(
    'Gender',
    label_encoder.classes_
)

age = st.slider('Age', 18, 92)

balance = st.number_input('Balance', min_value=0.0)

credit_score = st.number_input('Credit Score', min_value=0)

estimated_salary = st.number_input('Estimated Salary', min_value=0.0)

tenure = st.slider('Tenure', 0, 10)

num_of_products = st.slider('Number of Products', 1, 4)

has_cr_card = st.selectbox('Has Credit Card', [0, 1])

is_active_member = st.selectbox('Is Active Member', [0, 1])


# Create input dataframe

input_data = pd.DataFrame([{
    'CreditScore': credit_score,
    'Gender': gender,
    'Age': age,
    'Tenure': tenure,
    'Balance': balance,
    'NumOfProducts': num_of_products,
    'HasCrCard': has_cr_card,
    'IsActiveMember': is_active_member,
    'EstimatedSalary': estimated_salary,
    'Geography': geography
}])


# Label Encoding

label_encoded_data = label_encoder.transform(input_data['Gender'])

input_data['Gender'] = label_encoded_data


# One Hot Encoding

onehot_encoded_data = onehotencoder.transform(
    input_data[['Geography']]
)

onehot_encoded_df = pd.DataFrame(
    onehot_encoded_data,
    columns=onehotencoder.get_feature_names_out(['Geography'])
)


# Combine encoded data

input_data = pd.concat([
    input_data.drop(['Geography'], axis=1).reset_index(drop=True),
    onehot_encoded_df
], axis=1)


# Ensure exact training feature order

input_data = input_data[[
    'CreditScore',
    'Gender',
    'Age',
    'Tenure',
    'Balance',
    'NumOfProducts',
    'HasCrCard',
    'IsActiveMember',
    'EstimatedSalary',
    'Geography_France',
    'Geography_Germany',
    'Geography_Spain'
]]


# Feature Scaling

predicted_data = scaler.transform(input_data)


# Prediction

if st.button('Predict Churn'):

    prediction = model.predict(predicted_data, verbose=0)

    prediction_probability = prediction[0][0]

    if prediction_probability > 0.5:
        st.error(
            f'Customer is likely to churn. '
            f'Probability: {prediction_probability:.2%}'
        )
    else:
        st.success(
            f'Customer is unlikely to churn. '
            f'Probability of staying: {(1-prediction_probability):.2%}'
        )
