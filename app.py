import joblib
import pandas as pd
import streamlit as st
import tensorflow as tf
from ann_project.predict import ChurnPredictor

# Page configuration
st.set_page_config(
    page_title="Bank Customer ANN Suite",
    page_icon="📊",
    layout="centered",
)

# Cache classification predictor
@st.cache_resource
def load_churn_predictor() -> ChurnPredictor:
    return ChurnPredictor(
        preprocessor_path="artifacts/preprocessor.pkl",
        model_path="artifacts/churn_ann_model.keras",
    )

# Cache regression model & preprocessor
@st.cache_resource
def load_salary_artifacts():
    preprocessor = joblib.load("artifacts/salary_preprocessor.pkl")
    model = tf.keras.models.load_model("artifacts/salary_ann_model.keras")
    return preprocessor, model

def predict_salary(customer_data: dict, preprocessor, model) -> float:
    df_input = pd.DataFrame([customer_data])
    df_input["TenureByAge"] = df_input["Tenure"] / df_input["Age"]
    df_input["CreditScoreGivenAge"] = df_input["CreditScore"] / df_input["Age"]
    processed = preprocessor.transform(df_input)
    pred = float(model.predict(processed, verbose=0)[0][0])
    return round(pred, 2)

st.title("📊 Bank Customer ANN Prediction Suite")
st.write("Switch between **Churn Classification** and **Salary Regression** powered by TensorFlow/Keras.")

tab_churn, tab_salary = st.tabs(["🚨 Churn Prediction", "💰 Salary Estimation"])

# ==========================================
# TAB 1: CHURN CLASSIFICATION
# ==========================================
with tab_churn:
    try:
        churn_predictor = load_churn_predictor()
    except Exception as e:
        st.error(
            f"Churn artifacts not found. Run `uv run python -m ann_project.train` first.\n\nDetails: {e}"
        )
        st.stop()

    with st.form("churn_prediction_form"):
        st.subheader("Customer Profile (Churn Model)")
        col1, col2 = st.columns(2)

        with col1:
            geography = st.selectbox("Geography", ["France", "Germany", "Spain"], key="c_geo")
            gender = st.selectbox("Gender", ["Male", "Female"], key="c_gen")
            age = st.slider("Age", min_value=18, max_value=92, value=40, key="c_age")
            tenure = st.slider("Tenure (Years)", min_value=0, max_value=10, value=3, key="c_ten")
            credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=600, key="c_cs")

        with col2:
            balance = st.number_input("Account Balance ($)", min_value=0.0, value=60000.0, step=1000.0, key="c_bal")
            estimated_salary = st.number_input(
                "Estimated Salary ($)", min_value=0.0, value=50000.0, step=1000.0, key="c_sal"
            )
            num_of_products = st.selectbox("Number of Products", [1, 2, 3, 4], index=1, key="c_prod")
            has_cr_card = st.selectbox(
                "Has Credit Card?", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No", key="c_cc"
            )
            is_active_member = st.selectbox(
                "Is Active Member?", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No", key="c_act"
            )

        threshold = st.slider(
            "Decision Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Customers with predicted probability above this threshold are flagged as likely to churn.",
        )

        submitted_churn = st.form_submit_button("Predict Churn", use_container_width=True)

    if submitted_churn:
        customer_data = {
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": num_of_products,
            "HasCrCard": has_cr_card,
            "IsActiveMember": is_active_member,
            "EstimatedSalary": estimated_salary,
        }

        result = churn_predictor.predict(customer_data, threshold=threshold)[0]
        prob = result["churn_probability"]
        label = result["label"]

        st.divider()
        st.subheader("Churn Prediction Result")

        m1, m2 = st.columns(2)
        m1.metric("Churn Probability", f"{prob * 100:.2f}%")
        m2.metric("Status", label)

        st.progress(min(max(prob, 0.0), 1.0))

        if result["prediction"] == 1:
            st.warning(f"⚠️ High churn risk detected (probability ≥ {threshold:.2f}).")
        else:
            st.success(f"✅ Customer is likely to stay (probability < {threshold:.2f}).")

# ==========================================
# TAB 2: SALARY REGRESSION
# ==========================================
with tab_salary:
    try:
        salary_preprocessor, salary_model = load_salary_artifacts()
        salary_ready = True
    except Exception as e:
        salary_ready = False
        st.warning(
            f"Salary model artifacts not found. Run your `03_salary_regression.ipynb` notebook first to generate `artifacts/salary_preprocessor.pkl` and `artifacts/salary_ann_model.keras`.\n\nDetails: {e}"
        )

    if salary_ready:
        with st.form("salary_prediction_form"):
            st.subheader("Customer Profile (Salary Model)")
            s_col1, s_col2 = st.columns(2)

            with s_col1:
                s_geo = st.selectbox("Geography", ["France", "Germany", "Spain"], key="s_geo")
                s_gen = st.selectbox("Gender", ["Male", "Female"], key="s_gen")
                s_age = st.slider("Age", min_value=18, max_value=92, value=38, key="s_age")
                s_tenure = st.slider("Tenure (Years)", min_value=0, max_value=10, value=5, key="s_ten")
                s_cs = st.number_input("Credit Score", min_value=300, max_value=850, value=650, key="s_cs")

            with s_col2:
                s_bal = st.number_input("Account Balance ($)", min_value=0.0, value=85000.0, step=1000.0, key="s_bal")
                s_prod = st.selectbox("Number of Products", [1, 2, 3, 4], index=1, key="s_prod")
                s_cc = st.selectbox(
                    "Has Credit Card?", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No", key="s_cc"
                )
                s_act = st.selectbox(
                    "Is Active Member?", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No", key="s_act"
                )
                s_exited = st.selectbox(
                    "Customer Status (Exited)",
                    options=[0, 1],
                    format_func=lambda x: "Stayed (0)" if x == 0 else "Churned (1)",
                    key="s_exit",
                )

            submitted_salary = st.form_submit_button("Estimate Salary", use_container_width=True)

        if submitted_salary:
            salary_input = {
                "CreditScore": s_cs,
                "Geography": s_geo,
                "Gender": s_gen,
                "Age": s_age,
                "Tenure": s_tenure,
                "Balance": s_bal,
                "NumOfProducts": s_prod,
                "HasCrCard": s_cc,
                "IsActiveMember": s_act,
                "Exited": s_exited,
            }

            predicted_salary = predict_salary(salary_input, salary_preprocessor, salary_model)

            st.divider()
            st.subheader("Salary Estimation Result")
            st.metric("Predicted Estimated Salary", f"${predicted_salary:,.2f}")
