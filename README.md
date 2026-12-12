# 📊 Bank Customer ANN Prediction Suite (Classification & Regression)

An end-to-end Deep Learning project built with **TensorFlow / Keras**, managed with **uv**, and deployed via an interactive multi-tab **Streamlit** web application (`app.py`). It solves two distinct predictive tasks on `Churn_Modelling.csv`:
1. **Customer Churn Classification:** Predicts whether a customer will exit (`Exited = 1`) or stay (`Exited = 0`).
2. **Estimated Salary Regression:** Predicts a customer's continuous `EstimatedSalary` using a linear-output ANN.

---

## 🚀 Key Features
* **Reproducible Environment:** Fast dependency management and packaging powered by `uv` (`pyproject.toml`, `uv.lock`, and `requirements.txt`).
* **Leak-Free Feature Engineering:** Generates interaction features (`BalanceSalaryRatio`, `TenureByAge`, and `CreditScoreGivenAge` for churn; `TenureByAge` and `CreditScoreGivenAge` for salary) without target leakage.
* **Modular Classification Pipeline:** Clean `src/ann_project/` package (`preprocess.py`, `model.py`, `train.py`, `predict.py`) with `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`).
* **Deep Learning Architectures:**
  * **Churn Model:** Sequential Keras ANN (`Dense(64, relu)` → `Dense(32, relu)` → `Dense(1, sigmoid)`) trained with `Adam` and `binary_crossentropy`.
  * **Salary Model:** Sequential Keras ANN (`Dense(64, relu)` → `Dense(32, relu)` → `Dense(1, linear)`) trained with `Adam` and `mae` loss.
* **Multi-Tab Streamlit Web UI:** Interactive tabs for real-time **Churn Prediction** (with adjustable decision threshold) and **Salary Estimation**.

---

## 📁 Project Structure

```text
ann-project/
├── artifacts/                     # Saved .keras models & .pkl preprocessors
│   ├── churn_ann_model.keras
│   ├── preprocessor.pkl
│   ├── salary_ann_model.keras
│   └── salary_preprocessor.pkl
├── data/                          # Raw dataset (Churn_Modelling.csv)
├── logs/                          # TensorBoard training logs
├── notebooks/                     # Step-by-step EDA, training & inference notebooks
│   ├── 01_eda_and_feature_engineering.ipynb
│   ├── prediction.ipynb
│   └── 03_salary_regression.ipynb
├── src/
│   └── ann_project/
│       ├── __init__.py
│       ├── preprocess.py          # Feature engineering, splitting, scaling & encoding
│       ├── model.py               # Sequential Keras ANN architecture
│       ├── train.py               # End-to-end churn training & evaluation pipeline
│       └── predict.py             # Reusable ChurnPredictor inference class
├── app.py                         # Multi-tab Streamlit web application
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd ann-project
```

### 2. Install Dependencies with `uv`
```bash
uv sync
```
*(Or using standard `pip`: `pip install -r requirements.txt`)*

### 3. Add the Dataset
Place `Churn_Modelling.csv` inside `data/Churn_Modelling.csv`.

---

## 🛠️ Usage

### 1. Generate Model Artifacts
* **Churn Classification Model:**
  ```bash
  uv run python -m ann_project.train
  ```
* **Salary Regression Model:** Run all cells in `notebooks/03_salary_regression.ipynb` to export `artifacts/salary_preprocessor.pkl` and `artifacts/salary_ann_model.keras`.

### 2. Monitor Training with TensorBoard (Optional)
```bash
uv run tensorboard --logdir logs/fit
```

### 3. Launch the Multi-Tab Streamlit Web App
```bash
uv run streamlit run app.py
```
Open `http://localhost:8501` in your browser to switch between **Churn Prediction** and **Salary Estimation**.
