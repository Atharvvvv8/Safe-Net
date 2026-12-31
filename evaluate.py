
import os
import joblib
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# ============================================================
# SAFENET AI - MODEL EVALUATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)

TASKS = ["binary", "multiclass"]

print("=" * 60)
print("       SAFENET AI - MODEL EVALUATION")
print("=" * 60)


for task in TASKS:

    print("\n" + "=" * 60)
    print(f"EVALUATING {task.upper()} MODEL")
    print("=" * 60)

    # Load test data
    X_test = pd.read_csv(
        os.path.join(DATA_DIR, f"X_test_{task}.csv")
    )

    y_test = pd.read_csv(
        os.path.join(DATA_DIR, f"y_test_{task}.csv")
    ).squeeze("columns")

    # Load best saved pipeline
    model_path = os.path.join(
        MODEL_DIR,
        f"best_{task}_model.joblib"
    )

    model = joblib.load(model_path)

    # Predictions
    predictions = model.predict(X_test)

    # Classification report
    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()

    report_path = os.path.join(
        REPORT_DIR,
        f"{task}_detailed_evaluation.csv"
    )

    report_df.to_csv(report_path)

    print("\nCLASSIFICATION REPORT:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Confusion matrix
    labels = model.classes_

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    matrix_path = os.path.join(
        REPORT_DIR,
        f"{task}_best_confusion_matrix.csv"
    )

    matrix_df.to_csv(matrix_path)

    # Feature importance
    classifier = model.named_steps["model"]
    transformer = model.named_steps["feature_transform"]

    if hasattr(classifier, "feature_importances_"):

        feature_names = transformer.get_feature_names_out()

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": classifier.feature_importances_
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        )

        importance_path = os.path.join(
            REPORT_DIR,
            f"{task}_feature_importance.csv"
        )

        importance_df.to_csv(
            importance_path,
            index=False
        )

        print("\nTOP 10 IMPORTANT FEATURES:")
        print(importance_df.head(10).to_string(index=False))

    print("\nSaved evaluation report:")
    print(report_path)

    print("\nSaved confusion matrix:")
    print(matrix_path)

    print("\nEvaluation completed for:", task.upper())


print("\n" + "=" * 60)
print("       MODEL EVALUATION COMPLETED")
print("=" * 60)
