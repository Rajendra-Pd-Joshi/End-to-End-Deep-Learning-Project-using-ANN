import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain interaction features consistently for training and inference."""
    df = df.copy()
    df["BalanceSalaryRatio"] = df["Balance"] / (df["EstimatedSalary"] + 1)
    df["TenureByAge"] = df["Tenure"] / df["Age"]
    df["CreditScoreGivenAge"] = df["CreditScore"] / df["Age"]
    return df


def load_and_preprocess_data(
    data_path: str = "data/Churn_Modelling.csv",
    preprocessor_path: str = "artifacts/preprocessor.pkl",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Load raw CSV, engineer features, split, scale/encode, and save preprocessor."""
    df = pd.read_csv(data_path)

    # Drop non-predictive identifier columns
    cols_to_drop = ["RowNumber", "CustomerId", "Surname"]
    df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])

    # Apply feature engineering
    df = add_engineered_features(df)

    # Separate features and target
    X = df.drop(columns=["Exited"])
    y = df["Exited"]

    # Stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Define column types
    categorical_cols = ["Geography", "Gender"]
    numerical_cols = [col for col in X_train.columns if col not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_cols),
        ]
    )

    # Fit on training set only, transform both
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Save preprocessor artifact
    os.makedirs(os.path.dirname(preprocessor_path), exist_ok=True)
    joblib.dump(preprocessor, preprocessor_path)

    return X_train_processed, X_test_processed, y_train, y_test
