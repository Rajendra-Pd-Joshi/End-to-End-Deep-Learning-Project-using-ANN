import streamlit as st
from ann_project.predict import ChurnPredictor

# Page configuration
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="centered",
)


# Cache the predictor so artifacts load only once
@st.cache_resource
def load_predictor() -> ChurnPredictor:
    return ChurnPredictor(
        preprocessor_path="artifacts/preprocessor.pkl",
        model_path="artifacts/churn_ann_model.keras",
    )


st.title("📊 Bank Customer Churn Prediction")
st.write("Enter customer details below to estimate churn probability using the trained ANN model.")

# Load model & preprocessor
try:
    predictor = load_predictor()
except Exception as e:
    st.error(
        f"Could not load model artifacts. Please run `uv run python -m ann_project.train` first.\n\nDetails: {e}"
    )
    st.stop()

# Input Form
with st.form("churn_prediction_form"):
    st.subheader("Customer Profile")
    col1, col2 = st.columns(2)

    with col1:
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.slider("Age", min_value=18, max_value=92, value=40)
        tenure = st.slider("Tenure (Years)", min_value=0, max_value=10, value=3)
        credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=600)

    with col2:
        balance = st.number_input("Account Balance ($)", min_value=0.0, value=60000.0, step=1000.0)
        estimated_salary = st.number_input(
            "Estimated Salary ($)", min_value=0.0, value=50000.0, step=1000.0
        )
        num_of_products = st.selectbox("Number of Products", [1, 2, 3, 4], index=1)
        has_cr_card = st.selectbox(
            "Has Credit Card?", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No"
        )
        is_active_member = st.selectbox(
            "Is Active Member?", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No"
        )

    threshold = st.slider(
        "Decision Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Customers with predicted probability above this threshold are flagged as likely to churn.",
    )

    submitted = st.form_submit_button("Predict Churn", use_container_width=True)

# Inference & Results Display
if submitted:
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

    result = predictor.predict(customer_data, threshold=threshold)[0]
    prob = result["churn_probability"]
    label = result["label"]

    st.divider()
    st.subheader("Prediction Result")

    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("Churn Probability", f"{prob * 100:.2f}%")
    metric_col2.metric("Status", label)

    st.progress(min(max(prob, 0.0), 1.0))

    if result["prediction"] == 1:
        st.warning(f"⚠️ High churn risk detected (probability ≥ {threshold:.2f}).")
    else:
        st.success(f"✅ Customer is likely to stay (probability < {threshold:.2f}).")
