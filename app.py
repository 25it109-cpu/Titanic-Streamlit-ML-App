
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢"
)

@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "model.joblib")

st.title("🚢 Titanic Survival Prediction")
st.write("Predict passenger survival using Machine Learning.")

st.subheader("Enter Passenger Details")

pclass = st.selectbox("Ticket Class", [1, 2, 3])

sex = st.radio(
    "Gender",
    ["Female", "Male"],
    horizontal=True
)

age = st.slider("Passenger Age", 1, 80, 30)

fare = st.slider("Ticket Fare", 0, 500, 30)

if st.button("Predict Survival"):

    try:
        model = load_model()

        sex_value = 0 if sex == "Female" else 1

        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=["pclass", "sex", "age", "fare"]
        )

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("Passenger may have survived!")
        else:
            st.error("Passenger may not have survived.")

        st.metric(
            "Survival Probability",
            f"{probability:.1%}"
        )

        st.progress(float(probability))

    except FileNotFoundError:
        st.error("model.joblib is missing. Add your trained model.")

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.caption("Educational project using the Titanic dataset.")
