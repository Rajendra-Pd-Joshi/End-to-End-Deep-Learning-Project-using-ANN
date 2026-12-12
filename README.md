# 📊 Bank Customer Churn Prediction (End-to-End ANN)

An end-to-end Deep Learning classification project that predicts whether a bank customer will leave (`Exited = 1`) or stay (`Exited = 0`) using an **Artificial Neural Network (ANN)** built with **TensorFlow / Keras**, managed with **uv**, and deployed via an interactive **Streamlit** web application.

---

## 🚀 Key Features
* **Reproducible Environment:** Fast dependency management and packaging powered by `uv` (`pyproject.toml`, `uv.lock`, and `requirements.txt`).
* **Domain Feature Engineering:** Generates interaction features (`BalanceSalaryRatio`, `TenureByAge`, and `CreditScoreGivenAge`) consistently across training and inference.
* **Leakage-Free Preprocessing:** Stratified train-test split paired with a Scikit-Learn `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) serialized to `artifacts/preprocessor.pkl`.
* **Deep Learning Architecture:** Sequential Keras ANN (`Dense` + `ReLU` + `Dropout` -> `Sigmoid`) trained with the **Adam** optimizer, **Binary Cross-Entropy** loss, **EarlyStopping**, and **TensorBoard** monitoring.
* **Interactive Web UI:** Streamlit application (`app.py`) supporting real-time customer churn probability scoring and adjustable decision thresholds.

---

## 📁 Project Structure

```text
ann-project/
├── artifacts/                     # Saved trained model (.keras) & preprocessor (.pkl)
├── data/                          # Raw dataset (Churn_Modelling.csv)
├── logs/                          # TensorBoard training logs
├── notebooks/                     # Step-by-step EDA, training & prediction notebooks
│   ├── 01_eda_and_feature_engineering.ipynb
│   └── prediction.ipynb
├── src/
│   └── ann_project/
│       ├── __init__.py
│       ├── preprocess.py          # Feature engineering, splitting, scaling & encoding
│       ├── model.py               # Sequential Keras ANN architecture
│       ├── train.py               # End-to-end training & evaluation pipeline
│       └── predict.py             # Reusable ChurnPredictor inference class
├── app.py                         # Interactive Streamlit web application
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
*(Alternatively, if using standard `pip`: `pip install -r requirements.txt`)*

### 3. Add the Dataset
Place `Churn_Modelling.csv` inside the `data/` directory:
```text
data/Churn_Modelling.csv
```

---

## 🛠️ Usage

### 1. Train the ANN Model
Run the end-to-end training pipeline to preprocess the data, train the neural network, evaluate test metrics, and save artifacts (`artifacts/preprocessor.pkl` and `artifacts/churn_ann_model.keras`):
```bash
uv run python -m ann_project.train
```

### 2. Monitor Training with TensorBoard (Optional)
```bash
uv run tensorboard --logdir logs/fit
```
Open `http://localhost:6006` in your browser to inspect loss, accuracy, and AUC curves.

### 3. Run CLI Inference
Test single-customer prediction directly from the terminal:
```bash
uv run python -m ann_project.predict
```

### 4. Launch the Streamlit Web App
```bash
uv run streamlit run app.py
```
Open `http://localhost:8501` in your browser to interactively adjust customer attributes and view real-time churn predictions.

---

## 🧠 Model Summary
* **Input Features:** 14 transformed features (10 numerical/engineered + 4 one-hot encoded categorical columns)
* **Hidden Layers:** `Dense(64, relu)` → `Dropout(0.2)` → `Dense(32, relu)` → `Dropout(0.2)`
* **Output Layer:** `Dense(1, sigmoid)`
* **Optimizer & Loss:** `Adam (lr=0.001)` | `binary_crossentropy`
* **Evaluation Metrics:** Accuracy & ROC-AUC
