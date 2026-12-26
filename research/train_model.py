import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
    brier_score_loss
)

warnings.filterwarnings("ignore", category=FutureWarning)


#PROJECT CONFIGURATION

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(DATA_DIR, "outputs")
FEATURE_FILE = os.path.join(DATA_DIR, "secom.data")
LABEL_FILE = os.path.join(DATA_DIR, "secom_labels.data")

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CLASSIFICATION_THRESHOLD = 0.50


#LOADING THE DATASET

print("\nLOADING SECOM DATASET...")

if not os.path.exists(FEATURE_FILE):
    raise FileNotFoundError(
        "secom.data was not found inside the data folder."
    )

if not os.path.exists(LABEL_FILE):
    raise FileNotFoundError(
        "secom_labels.data was not found inside the data folder."
    )

X = pd.read_csv(
    FEATURE_FILE,
    sep=r"\s+",
    header=None,
    na_values=["NaN", "nan", "?"]
)

labels = pd.read_csv(
    LABEL_FILE,
    sep=r"\s+",
    header=None
)

y = pd.to_numeric(labels.iloc[:, 0], errors="coerce")

if y.isna().any():
    raise ValueError("The label file contains invalid outcome values.")

#convert labels:
#-1 = Pass -> 0
# 1 = Fail -> 1

if not set(y.unique()).issubset({-1, 1}):
    raise ValueError(
        f"Unexpected labels found: {sorted(y.unique())}"
    )

y = y.map({-1: 0, 1: 1}).astype(int)

if len(X) != len(y):
    raise ValueError(
        "Feature and label files have different numbers of rows."
    )

#Convert every sensor measurement to numeric

X = X.apply(pd.to_numeric, errors="coerce")

if X.shape[1] != 590:
    raise ValueError(
        f"Expected 590 sensor columns, found {X.shape[1]}."
    )

print("Dataset loaded successfully.")
print("Observations:", X.shape[0])
print("Sensor measurements:", X.shape[1])
print("Pass observations:", int((y == 0).sum()))
print("Failed observations:", int((y == 1).sum()))


#INITIAL DATA SUMMARY

total_observations = len(y)
total_failures = int(y.sum())
total_passes = total_observations - total_failures

overall_failure_rate = total_failures / total_observations

print("\nINITIAL DATA SUMMARY")
print(f"Total observations: {total_observations}")
print(f"Total failures: {total_failures}")
print(f"Total passes: {total_passes}")
print(f"Overall failure rate: {overall_failure_rate * 100:.2f}%")


#STRATIFIED 80/20 DATA SPLIT

print("\nCREATING STRATIFIED DATA SPLIT...")

all_indices = np.arange(len(y))

train_indices, test_indices = train_test_split(
    all_indices,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

X_train = X.iloc[train_indices].copy()
X_test = X.iloc[test_indices].copy()

y_train = y.iloc[train_indices].copy()
y_test = y.iloc[test_indices].copy()

print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))
print("Training failures:", int(y_train.sum()))
print("Testing failures:", int(y_test.sum()))


#BUILD THE MODEL PIPELINE

print("\nBUILDING LOGISTIC REGRESSION MODEL...")
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("feature_filter", VarianceThreshold(threshold=0.0)),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        penalty="l2",
        C=1.0,
        solver="liblinear",
        max_iter=5000,
        random_state=42
    ))
])


#TRAIN THE MODEL

print("\nTRAINING THE MODEL...")

model.fit(X_train, y_train)

print("Model training completed.")

retained_features = int(model.named_steps["feature_filter"].get_support().sum())

print("Original sensor features:", X.shape[1])
print("Retained sensor features:", retained_features)


#LOCKED TEST SET EVALUATION

print("\nOPENING LOCKED TEST SET FOR FINAL EVALUATION...")

failure_probabilities = model.predict_proba(X_test)[:, 1]

predictions = (failure_probabilities >= CLASSIFICATION_THRESHOLD).astype(int)

actual = y_test.to_numpy()


#PERFORMANCE METRICS

accuracy = accuracy_score(actual, predictions)
precision = precision_score(actual, predictions, zero_division=0)
recall = recall_score(actual, predictions, zero_division=0)
brier_score = brier_score_loss(actual, failure_probabilities)
matrix = confusion_matrix(actual, predictions, labels=[0, 1])

tn, fp, fn, tp = matrix.ravel()


#LOG10 LIKELIHOOD SCORE

epsilon = 1e-15

probabilities_of_actual_outcomes = np.where(
    actual == 1,
    failure_probabilities,
    1 - failure_probabilities
)

log10_likelihood = float(
    np.sum(
        np.log10(
            np.clip(
                probabilities_of_actual_outcomes, epsilon, 1
            )
        )
    )
)

average_log10_likelihood = (log10_likelihood / len(actual))


#CALIBRATION AND AVERAGE GAP

calibration_data = pd.DataFrame({
    "predicted_probability": failure_probabilities,
    "actual_outcome": actual
})

calibration_data["probability_group"] = pd.cut(
    calibration_data["predicted_probability"],
    bins=np.linspace(0, 1, 11),
    include_lowest=True,
    duplicates="drop"
)

calibration_table = (
    calibration_data.groupby("probability_group", observed=False).agg(
        observations=("actual_outcome", "size"),
        mean_predicted=("predicted_probability", "mean"),
        actual_failure_rate=("actual_outcome", "mean")
    )
    .dropna()
)

calibration_table = calibration_table[
    calibration_table["observations"] > 0
].copy()

calibration_table["absolute_gap"] = (
    calibration_table["mean_predicted"] - calibration_table["actual_failure_rate"]
).abs()

average_gap = float(
    calibration_table["absolute_gap"].mean()
)


#CONFIDENCE INTERVAL FOR RECALL

def wilson_interval(successes, total, z=1.96):

    if total == 0:
        return [None, None]

    proportion = successes / total

    denominator = 1 + (z ** 2 / total)

    center = (
        proportion + z ** 2 / (2 * total)
    ) / denominator

    margin = (
        z * np.sqrt(
            proportion * (1 - proportion) / total + z ** 2 / (4 * total ** 2)
        )
    ) / denominator

    return [
        max(0, center - margin),
        min(1, center + margin)
    ]

recall_interval = wilson_interval(
    tp,
    tp + fn
)


#PRINT RESULTS

print("\n FINAL MODEL RESULTS")

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"Brier score: {brier_score:.4f}")

print(f"Average calibration gap: {average_gap:.4f}")
print(f"Total log10 likelihood: {log10_likelihood:.4f}")
print(f"Mean log10 likelihood: {average_log10_likelihood:.4f}")

print("\nRECALL 95% CONFIDENCE INTERNAL")

if recall_interval[0] is not None:
    print(
        f"{recall_interval[0] * 100:.2f}% - "
        f"{recall_interval[1] * 100:.2f}%"
    )

print("\nCONFUSION MATRIX")
print(matrix)

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        actual,
        predictions,
        labels=[0, 1],
        target_names=["Pass", "Fail"],
        zero_division=0
    )
)


#SAVING THE MODEL

model_path = os.path.join(
    OUTPUT_DIR, "secom_logistic_model.joblib"
)

joblib.dump(model, model_path)


#SAVING RESULTS FOR THE WEBSITE

results = {
    "project": "SECOM Manufacturing Failure Prediction",
    "model": "Class-weighted Logistic Regression",
    "dataset": {
        "total_observations": total_observations,
        "total_sensor_features": int(X.shape[1]),
        "total_passes": total_passes,
        "total_failures": total_failures,
        "total_failure_rate": overall_failure_rate
    },

    "split": {
        "training_observations": len(X_train),
        "testing_observations": len(X_test),
        "training_failures": int(y_train.sum()),
        "testing_failures": int(y_test.sum()),
        "method": "Stratified 80/20",
        "random_state": RANDOM_STATE,
    },

    "model_settings": {
        "class_weight": "balanced",
        "penalty": "L2",
        "C": 1.0,
        "threshold": CLASSIFICATION_THRESHOLD,
        "retained_features": retained_features
    },

    "metrics": {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "brier_score": float(brier_score),
        "average_gap": average_gap,
        "log10_likelihood": log10_likelihood,
        "mean_log10_likelihood": float(average_log10_likelihood),
        "recall_95_percent_interval": recall_interval
    },

    "confusion_matrix": {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
}

results_path = os.path.join(
    OUTPUT_DIR,
    "results.json"
)

with open(results_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)


#SAVING TEST PREDICTIONS

predictions_df = pd.DataFrame({
    "original_row": test_indices,
    "actual_outcome": actual,
    "predicted_outcome": predictions,
    "predicted_failure_probability": failure_probabilities
})

predictions_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "test_predictions.csv"
    ),
    index=False
)


#SAVING CALIBRATION TABLE

calibration_table.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "calibration_results.csv"
    )
)


#CONFUSION MATRIX VISUALISATION

plt.figure(figsize=(7, 6))
plt.imshow(matrix)
plt.title("SECOM Model Confussion Matrix")
plt.xlabel("Predicted Outcome")
plt.ylabel("Actual Outcome")
plt.xticks([0, 1], ["Pass", "Fail"])
plt.yticks([0, 1], ["Pass", "Fail"])

for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            str(matrix[i, j]),
            ha="center",
            va="center",
            fontsize=14
        )

plt.colorbar()
plt.tight_layout()
plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "confusion_matrix.png"
    ),
    dpi=200
)

plt.close()


#COMPLETION 

print("PROJECT MODELING COMPLETED")

print("\nFiles saved inside the outputs folder:")

print("1. secom_logistic_model.joblib")
print("2. results.json")
print("3. test_predictions.csv")
print("4. calibration_results.csv")
print("5. confusion_matrix.png")

print("\nUse results.json for the React website")
