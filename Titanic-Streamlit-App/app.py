
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Load model only once
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model.joblib"
    return joblib.load(model_path)

# Application heading
st.title("🚢 Titanic Survival Prediction")

st.write(
    "Enter passenger details below to predict "
    "the estimated chance of survival."
)

st.divider()

# User inputs
st.subheader("Passenger Details")

pclass = st.selectbox(
    "Ticket Class",
    [1, 2, 3]
)

sex = st.radio(
    "Gender",
    ["Female", "Male"],
    horizontal=True
)

age = st.slider(
    "Passenger Age",
    min_value=1,
    max_value=80,
    value=30
)

fare = st.slider(
    "Ticket Fare",
    min_value=0,
    max_value=500,
    value=30
)

st.divider()

# Prediction button
if st.button("Predict Survival", type="primary"):

    try:
        model = load_model()

        # Convert gender into numeric format
        sex_value = 0 if sex == "Female" else 1

        # Maintain the original training feature order
        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=["pclass", "sex", "age", "fare"]
        )

        # Make prediction
        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("The model predicts that the passenger may have survived.")
        else:
            st.error("The model predicts that the passenger may not have survived.")

        st.metric(
            "Estimated Survival Probability",
            f"{probability:.1%}"
        )

        st.progress(float(probability))

        st.caption(
            "This is an educational machine learning project "
            "based on historical Titanic passenger data. "
            "It is not a guarantee of actual survival."
        )

    except FileNotFoundError:
        st.error("Model file is missing. Please add model.joblib.")

    except Exception as error:
        st.error(f"Prediction could not be completed: {error}")

st.divider()

st.caption("Developed using Python, Scikit-learn and Streamlit.")
