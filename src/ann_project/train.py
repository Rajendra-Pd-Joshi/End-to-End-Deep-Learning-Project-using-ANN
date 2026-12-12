import datetime
import os
from tensorflow.keras.callbacks import EarlyStopping, TensorBoard
from ann_project.model import build_ann_model
from ann_project.preprocess import load_and_preprocess_data


def train_pipeline(
    data_path: str = "data/Churn_Modelling.csv",
    preprocessor_path: str = "artifacts/preprocessor.pkl",
    model_path: str = "artifacts/churn_ann_model.keras",
    epochs: int = 100,
    batch_size: int = 32,
):
    """End-to-end training pipeline."""
    print("1. Loading and preprocessing data...")
    X_train, X_test, y_train, y_test = load_and_preprocess_data(
        data_path=data_path,
        preprocessor_path=preprocessor_path,
    )

    print(f"2. Building ANN model with {X_train.shape[1]} input features...")
    model = build_ann_model(input_dim=X_train.shape[1])

    # Callbacks
    log_dir = os.path.join("logs", "fit", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    tensorboard_cb = TensorBoard(log_dir=log_dir, histogram_freq=1)
    early_stopping_cb = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1,
    )

    print("3. Starting training...")
    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[tensorboard_cb, early_stopping_cb],
        verbose=1,
    )

    # Evaluate final model
    loss, accuracy, auc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Evaluation -> Loss: {loss:.4f} | Accuracy: {accuracy:.4f} | AUC: {auc:.4f}")

    # Save trained model
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)
    print(f"4. Model saved to {model_path} and preprocessor saved to {preprocessor_path}")


if __name__ == "__main__":
    train_pipeline()
