from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent


@st.cache_resource
def load_artifacts(model_path: Path, features_path: Path):
    loaded_model = joblib.load(model_path)
    loaded_features = joblib.load(features_path)
    return loaded_model, loaded_features


st.set_page_config(page_title="Titanic Predictor", page_icon="🚢")
st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details to predict survival probability.")

try:
    model, model_features = load_artifacts(
        BASE_DIR / "titanic_model.pkl",
        BASE_DIR / "model_features.pkl",
    )
except FileNotFoundError as exc:
    st.error(f"Missing required model file: {exc.filename}")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3], index=2)
    sex = st.radio("Sex", ["male", "female"])
    age = st.slider("Age", 0.0, 80.0, 28.0)
    embarked = st.selectbox(
        "Embarkation Port", ["Southampton", "Cherbourg", "Queenstown"]
    )

with col2:
    fare = st.number_input("Fare Paid ($)", value=15.0, min_value=0.0)
    sibsp = st.number_input("Siblings / Spouses aboard", value=0, min_value=0, step=1)
    parch = st.number_input("Parents / Children aboard", value=0, min_value=0, step=1)

if st.button("Predict Survival", type="primary"):
    is_male = 1 if sex == "male" else 0
    is_alone = 1 if (sibsp == 0 and parch == 0) else 0
    is_adult_male = 1 if (is_male and age >= 16) else 0

    input_data = {
        "pclass": pclass,
        "age": age,
        "sibsp": sibsp,
        "parch": parch,
        "fare": fare,
        "adult_male": is_adult_male,
        "alone": is_alone,
        "sex_male": int(sex == "male"),
        "embarked_Q": int(embarked == "Queenstown"),
        "embarked_S": int(embarked == "Southampton"),
        "who_man": int(sex == "male" and age >= 16),
        "who_woman": int(sex == "female" and age >= 16),
    }

    features = [col for col in model_features if col != "embark_town"]
    missing_cols = [col for col in features if col not in input_data]
    if missing_cols:
        st.error(f"Input is missing expected model features: {missing_cols}")
        st.stop()

    input_df = pd.DataFrame([input_data])[features]

    prediction = model.predict(input_df)[0]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_df)[0]
        survived_idx = list(model.classes_).index(1) if 1 in getattr(model, "classes_", []) else 1
        prob_survived = float(proba[survived_idx])
        prob_text = f" Survival Chance: **{prob_survived * 100:.1f}%**"
    else:
        prob_text = ""

    st.divider()
    if prediction == 1:
        st.success(f"**Survived!**{prob_text}")
    else:
        st.error(f"**Did not survive.**{prob_text}")
