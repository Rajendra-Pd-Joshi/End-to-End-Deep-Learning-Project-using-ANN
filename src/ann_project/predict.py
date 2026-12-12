import joblib
import pandas as pd
import tensorflow as tf
from ann_project.preprocess import add_engineered_features


class ChurnPredictor:
    """Inference wrapper for loading saved preprocessor and ANN model."""

    def __init__(
        self,
        preprocessor_path: str = "artifacts/preprocessor.pkl",
        model_path: str = "artifacts/churn_ann_model.keras",
    ):
        self.preprocessor = joblib.load(preprocessor_path)
        self.model = tf.keras.models.load_model(model_path)

    def predict(self, customer_data: dict | pd.DataFrame, threshold: float = 0.5) -> list[dict]:
        """Predict churn probability and class label for single or batch customer inputs."""
        if isinstance(customer_data, dict):
            df_input = pd.DataFrame([customer_data])
        else:
            df_input = customer_data.copy()

        df_fe = add_engineered_features(df_input)
        processed = self.preprocessor.transform(df_fe)
        probabilities = self.model.predict(processed, verbose=0).flatten()

        results = []
        for prob in probabilities:
            pred = int(prob >= threshold)
            results.append(
                {
                    "churn_probability": round(float(prob), 4),
                    "prediction": pred,
                    "label": "Likely to Churn" if pred == 1 else "Likely to Stay",
                }
            )
        return results


if __name__ == "__main__":
    sample_customer = {
        "CreditScore": 600,
        "Geography": "France",
        "Gender": "Male",
        "Age": 40,
        "Tenure": 3,
        "Balance": 60000.0,
        "NumOfProducts": 2,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "EstimatedSalary": 50000.0,
    }

    predictor = ChurnPredictor()
    output = predictor.predict(sample_customer)
    print("Prediction Result:", output[0])
