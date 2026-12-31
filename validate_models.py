
import os
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)


def validate_model(model_name, model_path, x_path, y_path):

    print("\n" + "=" * 65)
    print(f"  VALIDATING {model_name.upper()} MODEL")
    print("=" * 65)

    model = joblib.load(model_path)

    X_test = pd.read_csv(x_path)
    y_test = pd.read_csv(y_path).squeeze("columns")

    # Match feature order with the saved model
    if hasattr(model, "feature_names_in_"):
        X_test = X_test[list(model.feature_names_in_)]

    print(f"\nTest records: {len(X_test)}")
    print("Generating predictions...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="weighted", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="weighted", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, average="weighted", zero_division=0
    )
    macro_f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )

    print("\nMODEL PERFORMANCE")
    print("-" * 45)
    print(f"Accuracy          : {accuracy:.4f}")
    print(f"Weighted Precision: {precision:.4f}")
    print(f"Weighted Recall   : {recall:.4f}")
    print(f"Weighted F1 Score : {f1:.4f}")
    print(f"Macro F1 Score    : {macro_f1:.4f}")

    print("\nCLASSIFICATION REPORT")
    print("-" * 45)

    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    print(report)

    print("\nCONFUSION MATRIX")
    print("-" * 45)

    labels = sorted(pd.unique(y_test).tolist())
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    print(matrix)

    # Save detailed results
    report_df = pd.DataFrame(
        classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )
    ).transpose()

    report_file = os.path.join(
        REPORT_DIR,
        f"{model_name}_validation_report.csv"
    )
    report_df.to_csv(report_file)

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    matrix_file = os.path.join(
        REPORT_DIR,
        f"{model_name}_validation_confusion_matrix.csv"
    )
    matrix_df.to_csv(matrix_file)

    predictions_df = pd.DataFrame({
        "Actual": y_test,
        "Predicted": predictions
    })

    predictions_file = os.path.join(
        REPORT_DIR,
        f"{model_name}_validation_predictions.csv"
    )
    predictions_df.to_csv(predictions_file, index=False)

    print("\nSaved reports:")
    print(report_file)
    print(matrix_file)
    print(predictions_file)

    return accuracy, macro_f1


if __name__ == "__main__":

    print("=" * 65)
    print("       SAFENET AI - MODEL VALIDATION")
    print("=" * 65)

    binary_results = validate_model(
        "binary",
        os.path.join(MODEL_DIR, "best_binary_model.joblib"),
        os.path.join(DATA_DIR, "X_test_binary.csv"),
        os.path.join(DATA_DIR, "y_test_binary.csv")
    )

    multiclass_results = validate_model(
        "multiclass",
        os.path.join(MODEL_DIR, "best_multiclass_model.joblib"),
        os.path.join(DATA_DIR, "X_test_multiclass.csv"),
        os.path.join(DATA_DIR, "y_test_multiclass.csv")
    )

    print("\n" + "=" * 65)
    print("       VALIDATION COMPLETED")
    print("=" * 65)

    print(f"\nBinary Accuracy    : {binary_results[0]:.4f}")
    print(f"Binary Macro F1    : {binary_results[1]:.4f}")

    print(f"\nMulticlass Accuracy: {multiclass_results[0]:.4f}")
    print(f"Multiclass Macro F1: {multiclass_results[1]:.4f}")
