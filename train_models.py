
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from sklearn.utils.class_weight import compute_sample_weight

# ==========================================
# SAFENET AI - AUDITED MODEL TRAINING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed" / "audited"
MODEL_DIR = BASE_DIR / "models" / "audited"
REPORT_DIR = BASE_DIR / "reports" / "audited"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

LOG_FEATURES = [
    "SRC_TO_DST_SECOND_BYTES",
    "DST_TO_SRC_SECOND_BYTES"
]

print("=" * 60)
print("       SAFENET AI - AUDITED MODEL TRAINING")
print("=" * 60)


# ==========================================
# LOAD DATA
# ==========================================

def load_data(task):

    X_train = pd.read_csv(DATA_DIR / f"X_train_{task}.csv")
    X_test = pd.read_csv(DATA_DIR / f"X_test_{task}.csv")

    y_train = pd.read_csv(
        DATA_DIR / f"y_train_{task}.csv"
    ).squeeze("columns")

    y_test = pd.read_csv(
        DATA_DIR / f"y_test_{task}.csv"
    ).squeeze("columns")

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Feature columns do not match.")

    X_train = X_train.apply(pd.to_numeric, errors="raise")
    X_test = X_test.apply(pd.to_numeric, errors="raise")

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    for col in LOG_FEATURES:
        if col in X_train.columns:
            if (X_train[col].dropna() < 0).any():
                raise ValueError(f"Negative values in {col}")

            if (X_test[col].dropna() < 0).any():
                raise ValueError(f"Negative values in {col}")

    print(f"\n{task.upper()} DATA")
    print("Training:", X_train.shape)
    print("Testing:", X_test.shape)

    return X_train, X_test, y_train, y_test


# ==========================================
# MODELS
# ==========================================

def get_models():

    return {
        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
            max_depth=None
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            n_jobs=-1,
            max_features="sqrt"
        ),

        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.1,
            max_leaf_nodes=31,
            random_state=42
        )
    }


# ==========================================
# PIPELINE
# ==========================================

def create_pipeline(model, columns):

    log_columns = [
        col for col in LOG_FEATURES
        if col in columns
    ]

    transformers = []

    if log_columns:
        transformers.append(
            (
                "log_features",
                FunctionTransformer(
                    np.log1p,
                    feature_names_out="one-to-one"
                ),
                log_columns
            )
        )

    feature_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="passthrough",
        verbose_feature_names_out=False
    )

    return Pipeline(
        steps=[
            ("feature_transform", feature_transformer),

            ("imputer", SimpleImputer(strategy="median")),

            ("model", model)
        ]
    )


# ==========================================
# TRAIN AND EVALUATE
# ==========================================

def train_and_evaluate(task):

    X_train, X_test, y_train, y_test = load_data(task)

    models = get_models()

    results = []

    best_model = None
    best_name = ""
    best_score = -1

    # Balanced weights calculated once per task.
    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    for name, classifier in models.items():

        print("\n" + "=" * 60)
        print(f"Training {name} | {task.upper()}")
        print("=" * 60)

        pipeline = create_pipeline(
            classifier,
            X_train.columns.tolist()
        )

        start = time.time()

        pipeline.fit(
            X_train,
            y_train,
            model__sample_weight=sample_weights
        )

        training_time = round(time.time() - start, 2)

        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )

        weighted_f1 = f1_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )

        macro_f1 = f1_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        )

        print(f"Accuracy:    {accuracy:.4f}")
        print(f"Precision:   {precision:.4f}")
        print(f"Recall:      {recall:.4f}")
        print(f"Weighted F1: {weighted_f1:.4f}")
        print(f"Macro F1:    {macro_f1:.4f}")
        print(f"Time:        {training_time}s")

        model_key = name.lower().replace(" ", "_")

        # Save individual model.
        joblib.dump(
            pipeline,
            MODEL_DIR / f"{task}_{model_key}.joblib"
        )

        # Classification report.
        report = classification_report(
            y_test,
            predictions,
            zero_division=0
        )

        (REPORT_DIR / f"{task}_{model_key}_report.txt").write_text(
            report,
            encoding="utf-8"
        )

        # Detailed metrics.
        detailed = classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )

        pd.DataFrame(detailed).transpose().to_csv(
            REPORT_DIR / f"{task}_{model_key}_detailed.csv"
        )

        # Confusion matrix.
        labels = sorted(
            pd.unique(
                pd.concat([y_train, y_test])
            ).tolist()
        )

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=labels
        )

        pd.DataFrame(
            matrix,
            index=labels,
            columns=labels
        ).to_csv(
            REPORT_DIR / f"{task}_{model_key}_confusion_matrix.csv"
        )

        # Feature importance.
        estimator = pipeline.named_steps["model"]

        if hasattr(estimator, "feature_importances_"):

            feature_names = (
                pipeline.named_steps[
                    "feature_transform"
                ].get_feature_names_out()
            )

            importance = pd.DataFrame({
                "Feature": feature_names,
                "Importance": estimator.feature_importances_
            })

            importance = importance.sort_values(
                "Importance",
                ascending=False
            )

            importance.to_csv(
                REPORT_DIR / f"{task}_{model_key}_feature_importance.csv",
                index=False
            )

        results.append({
            "Task": task,
            "Model": name,
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "Weighted F1": round(weighted_f1, 4),
            "Macro F1": round(macro_f1, 4),
            "Training Time (seconds)": training_time
        })

        if macro_f1 > best_score:

            best_score = macro_f1
            best_model = pipeline
            best_name = name

    # Save best model.
    joblib.dump(
        best_model,
        MODEL_DIR / f"best_{task}_model.joblib"
    )

    # Save comparison.
    results_df = pd.DataFrame(results).sort_values(
        "Macro F1",
        ascending=False
    )

    results_df.to_csv(
        REPORT_DIR / f"{task}_model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print(f"BEST {task.upper()} MODEL: {best_name}")
    print(f"MACRO F1: {best_score:.4f}")
    print("=" * 60)

    print(results_df.to_string(index=False))

    return results_df


# ==========================================
# RUN
# ==========================================

if __name__ == "__main__":

    binary_results = train_and_evaluate("binary")

    multiclass_results = train_and_evaluate("multiclass")

    print("\n" + "=" * 60)
    print("       AUDITED TRAINING COMPLETED")
    print("=" * 60)

    print("\nModels:", MODEL_DIR)
    print("Reports:", REPORT_DIR)

    print("\nSAFENET AI AUDITED EXPERIMENT SUCCESSFUL!")
