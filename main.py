from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import kagglehub

# Download latest version
path = kagglehub.dataset_download("oktayrdeki/heart-disease")

print("Path to dataset files:", path)


# Load and clean the heart disease dataset.
dataset_file = Path(path) / "heart_disease.csv"
df = pd.read_csv(dataset_file)
df = df.drop_duplicates().reset_index(drop=True)

# Separate the prediction target from patient features.
target_column = "Heart Disease Status"
X_raw = df.drop(columns=target_column)
y = df[target_column].map({"No": 0, "Yes": 1}).astype("int8")

numeric_columns = X_raw.select_dtypes(include="number").columns.tolist()
categorical_columns = X_raw.select_dtypes(exclude="number").columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

# NOTE: this preprocessor is a *template*, not fit here. Every model pipeline
# below gets its own clone() so imputation/scaling/encoding are refit inside
# each cross-validation fold on that fold's training data only. Fitting it
# once on the full dataset (as before) would leak test-set statistics
# (feature means, category frequencies) into every fold.
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns),
])

print(f"Rows after duplicate removal: {len(df)}")
print(f"Raw feature columns: {len(numeric_columns)} numeric, {len(categorical_columns)} categorical")
print(f"Missing values per column (top 10):")
print(X_raw.isna().sum().sort_values(ascending=False).head(10))
print(f"Target distribution: {y.value_counts().sort_index().to_dict()} "
      f"({y.mean():.1%} positive)")
df.head()

from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split

# Keep validation data separate so threshold tuning does not use the test set.
X_train_full, X_test_raw, y_train_full, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y
)
X_train_raw, X_val_raw, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

baseline = DummyClassifier(strategy="stratified", random_state=42)
baseline.fit(X_train_raw, y_train)
baseline_pred = baseline.predict(X_test_raw)
baseline_proba = baseline.predict_proba(X_test_raw)[:, 1]

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

print(f"Split sizes -> train: {len(X_train_raw)}, val: {len(X_val_raw)}, test: {len(X_test_raw)}")
print("\nBaseline (stratified random guessing) - test set:")
print(f"  Accuracy: {accuracy_score(y_test, baseline_pred):.3f}")
print(f"  F1:       {f1_score(y_test, baseline_pred, zero_division=0):.3f}")
print(f"  ROC-AUC:  {roc_auc_score(y_test, baseline_proba):.3f}")

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from scipy.stats import loguniform, randint, uniform
from xgboost import XGBClassifier

neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
scale_pos_weight = neg / pos
print(f"Train class counts -> negative: {neg}, positive: {pos}, "
      f"scale_pos_weight: {scale_pos_weight:.2f}")

model_specs = {
    "SVM": (
        SVC(class_weight="balanced", probability=True, random_state=42),
        {
            "classifier__C": loguniform(1e-2, 1e2),
            "classifier__gamma": loguniform(1e-4, 1e0),
            "classifier__kernel": ["rbf"],
        },
    ),
    "Logistic Regression": (
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42),
        {
            # penalty left at its default ("l2"); setting it explicitly
            # throws a FutureWarning as of sklearn 1.8 (deprecated in
            # favor of l1_ratio).
            "classifier__C": loguniform(1e-3, 1e2),
        },
    ),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1),
        # n_jobs=1 here (not -1): RandomizedSearchCV below already
        # parallelizes across n_jobs=-1, so parallelizing the estimator
        # too oversubscribes CPU cores and was throwing loky
        # "worker stopped" warnings.
        {
            "classifier__n_estimators": randint(150, 600),
            "classifier__max_depth": randint(3, 20),
            "classifier__min_samples_leaf": randint(1, 10),
            "classifier__max_features": ["sqrt", "log2", None],
        },
    ),
    "XGBoost": (
        XGBClassifier(
            eval_metric="logloss", random_state=42, n_jobs=1,
            scale_pos_weight=scale_pos_weight,
        ),  # n_jobs=1 for the same oversubscription reason as above
        {
            "classifier__n_estimators": randint(150, 500),
            "classifier__max_depth": randint(3, 8),
            "classifier__learning_rate": loguniform(1e-3, 3e-1),
            "classifier__subsample": uniform(0.6, 0.4),
            "classifier__colsample_bytree": uniform(0.6, 0.4),
        },
    ),
}

from sklearn.model_selection import RandomizedSearchCV

search_results = {}
cv_summary_rows = []

for model_name, (estimator, param_distributions) in model_specs.items():
    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", estimator),
    ])
    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_distributions,
        n_iter=25,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train_raw, y_train)
    search_results[model_name] = search

    best_idx = search.best_index_
    cv_summary_rows.append({
        "Model": model_name,
        "CV ROC-AUC (mean)": search.cv_results_["mean_test_score"][best_idx],
        "CV ROC-AUC (std)": search.cv_results_["std_test_score"][best_idx],
        "Best params": search.best_params_,
    })
    print(f"{model_name}: best CV ROC-AUC = {search.best_score_:.3f} "
          f"(+/- {search.cv_results_['std_test_score'][best_idx]:.3f})")

cv_summary_df = pd.DataFrame(cv_summary_rows).sort_values("CV ROC-AUC (mean)", ascending=False)
print("\nCross-validated model comparison (selection basis — test set not used yet):")
print(cv_summary_df[["Model", "CV ROC-AUC (mean)", "CV ROC-AUC (std)"]].round(3).to_string(index=False))

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

best_model_name = cv_summary_df.iloc[0]["Model"]
best_pipeline = search_results[best_model_name].best_estimator_
print(f"Selected model (by CV ROC-AUC): {best_model_name}")
print(f"Best hyperparameters: {search_results[best_model_name].best_params_}\n")


def compute_metrics(pipeline, X, y_true):
    preds = pipeline.predict(X)
    proba = pipeline.predict_proba(X)[:, 1]
    return {
        "Accuracy": accuracy_score(y_true, preds),
        "Precision": precision_score(y_true, preds, zero_division=0),
        "Recall": recall_score(y_true, preds, zero_division=0),
        "F1": f1_score(y_true, preds, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, proba),
    }


train_metrics = compute_metrics(best_pipeline, X_train_raw, y_train)
test_metrics = compute_metrics(best_pipeline, X_test_raw, y_test)

overfit_check = pd.DataFrame([train_metrics, test_metrics], index=["Train", "Test"]).round(3)
print("Train vs. test — a big gap here means overfitting, not generalization:")
print(overfit_check.to_string())

test_predictions = best_pipeline.predict(X_test_raw)
print("\nTest set classification report (default 0.5 threshold):")
print(classification_report(y_test, test_predictions, target_names=["No disease", "Disease"], zero_division=0))
print("Confusion matrix:")
print(confusion_matrix(y_test, test_predictions))

import numpy as np
from sklearn.metrics import precision_recall_curve

# Tune the threshold on the VALIDATION set only.
val_proba = best_pipeline.predict_proba(X_val_raw)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_val, val_proba)

f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-9)
best_f1_idx = np.argmax(f1_scores[:-1])  # last point has no matching threshold
tuned_threshold = thresholds[best_f1_idx]

print(f"Threshold selected on validation set: {tuned_threshold:.3f} "
      f"-> val F1 = {f1_scores[best_f1_idx]:.3f}")

# Apply that fixed threshold to the TEST set exactly once, for reporting.
test_proba = best_pipeline.predict_proba(X_test_raw)[:, 1]
tuned_predictions = (test_proba >= tuned_threshold).astype(int)
tuned_f1 = f1_score(y_test, tuned_predictions, zero_division=0)

print(f"\nDefault threshold: 0.500 -> test F1 = {test_metrics['F1']:.3f}")
print(f"Tuned threshold:    {tuned_threshold:.3f} -> test F1 = {tuned_f1:.3f}")

print("\nClassification report on the test set at the tuned threshold:")
print(classification_report(y_test, tuned_predictions, target_names=["No disease", "Disease"], zero_division=0))
print("Confusion matrix at the tuned threshold:")
print(confusion_matrix(y_test, tuned_predictions))

from sklearn.inspection import permutation_importance

perm_result = permutation_importance(
    best_pipeline, X_test_raw, y_test,
    scoring="roc_auc", n_repeats=15, random_state=42, n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": X_test_raw.columns,
    "Importance (mean)": perm_result.importances_mean,
    "Importance (std)": perm_result.importances_std,
}).sort_values("Importance (mean)", ascending=False)

print(f"Top features by permutation importance ({best_model_name}):")
print(importance_df.head(15).round(4).to_string(index=False))

import joblib

model_path = Path.cwd() / f"heart_disease_{best_model_name.lower().replace(' ', '_')}.joblib"
joblib.dump({
    "pipeline": best_pipeline,
    "tuned_threshold": tuned_threshold,
    "feature_names": list(X_test_raw.columns),
    "model_name": best_model_name,
}, model_path)

print(f"Saved: {model_path}")
print("Reload with: joblib.load(path)['pipeline'].predict_proba(new_X_raw)")

import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Heart Disease Prediction Analysis", fontsize=18, fontweight="bold")

# Target distribution
class_counts = y.map({0: "No disease", 1: "Disease"}).value_counts()
axes[0, 0].bar(class_counts.index, class_counts.values, color=["#4C78A8", "#E45756"])
axes[0, 0].set_title("Target Class Distribution")
axes[0, 0].set_ylabel("Number of patients")
for index, value in enumerate(class_counts.values):
    axes[0, 0].text(index, value + class_counts.max() * 0.02, f"{value:,}", ha="center")

# Cross-validated model comparison, with std-dev error bars
cv_plot_df = cv_summary_df.set_index("Model")
axes[0, 1].bar(
    cv_plot_df.index, cv_plot_df["CV ROC-AUC (mean)"],
    yerr=cv_plot_df["CV ROC-AUC (std)"], capsize=5, color="#4C78A8",
)
axes[0, 1].axhline(roc_auc_score(y_test, baseline_proba), color="gray", linestyle="--",
                    label="Baseline (random)")
axes[0, 1].set_title("Cross-Validated ROC-AUC by Model (+/- std)")
axes[0, 1].set_ylabel("ROC-AUC")
axes[0, 1].set_ylim(0, 1)
axes[0, 1].tick_params(axis="x", rotation=20)
axes[0, 1].legend()

# Top permutation-importance features
top_features = importance_df.head(10).iloc[::-1]
axes[1, 0].barh(top_features["Feature"], top_features["Importance (mean)"],
                 xerr=top_features["Importance (std)"], color="#54A24B")
axes[1, 0].set_title(f"Top Features by Permutation Importance ({best_model_name})")
axes[1, 0].set_xlabel("Drop in ROC-AUC when shuffled")

# Confusion matrix at the tuned threshold
tuned_confusion = confusion_matrix(y_test, tuned_predictions)
image = axes[1, 1].imshow(tuned_confusion, cmap="Blues")
axes[1, 1].set_title(f"Confusion Matrix: {best_model_name} (tuned threshold {tuned_threshold:.2f})")
axes[1, 1].set_xlabel("Predicted label")
axes[1, 1].set_ylabel("True label")
axes[1, 1].set_xticks([0, 1], ["No disease", "Disease"])
axes[1, 1].set_yticks([0, 1], ["No disease", "Disease"])
for row in range(tuned_confusion.shape[0]):
    for column in range(tuned_confusion.shape[1]):
        axes[1, 1].text(column, row, f"{tuned_confusion[row, column]:,}", ha="center", va="center",
                         color="white" if tuned_confusion[row, column] > tuned_confusion.max() / 2 else "black",
                         fontsize=14)
fig.colorbar(image, ax=axes[1, 1], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()
