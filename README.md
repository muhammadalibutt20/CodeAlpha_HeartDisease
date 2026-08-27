# ❤️ Heart Disease Classification

A machine learning project that predicts whether a patient is likely to have heart disease based on their health and medical-related features.

The project includes data preprocessing, multiple machine learning models, hyperparameter tuning, model evaluation, feature importance analysis, and saving the trained model for future predictions.

## 📌 Project Overview

The dataset is downloaded from Kaggle and processed using Python. The target variable, **Heart Disease Status**, is converted into binary labels:

* `0` → No disease
* `1` → Disease

The project uses a complete machine learning pipeline to preprocess the data and train different classification models.

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* SciPy
* Matplotlib
* KaggleHub
* Joblib

## 🔄 Workflow

```text
Kaggle Dataset
      ↓
Data Loading
      ↓
Duplicate Removal
      ↓
Missing Value Handling
      ↓
Feature Encoding & Scaling
      ↓
Train / Validation / Test Split
      ↓
5-Fold Cross-Validation
      ↓
Model Comparison
      ↓
Hyperparameter Tuning
      ↓
Best Model Selection
      ↓
Threshold Tuning
      ↓
Final Evaluation
      ↓
Feature Importance Analysis
      ↓
Save Trained Model
```

## 🤖 Machine Learning Models

The project compares four classification algorithms:

1. **Support Vector Machine (SVM)**
2. **Logistic Regression**
3. **Random Forest**
4. **XGBoost**

Each model is placed inside a Scikit-learn Pipeline together with the preprocessing steps.

## 🧹 Data Preprocessing

The preprocessing pipeline includes:

* Removing duplicate records
* Separating features and target
* Handling missing numerical values using median imputation
* Handling missing categorical values using the most frequent value
* Standardizing numerical features
* One-hot encoding categorical features
* Handling class imbalance

The preprocessing is fitted inside the cross-validation pipeline to help prevent data leakage.

## 🔍 Model Selection & Tuning

Each model is evaluated using **5-fold stratified cross-validation**.

Hyperparameters are optimized using `RandomizedSearchCV`, with **ROC-AUC** used as the optimization metric.
The model with the best cross-validation ROC-AUC is selected as the final model.

## 📊 Evaluation Metrics

The selected model is evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Confusion Matrix

The project also compares training and testing performance to check for potential overfitting.

## 🎯 Threshold Tuning

Instead of relying only on the default `0.5` probability threshold, the project tunes the classification threshold using the validation set to find a threshold that improves the F1-score.

The selected threshold is then applied to the test set for final evaluation.

## 📈 Feature Importance

Permutation importance is used to identify which patient features have the greatest impact on the model's ROC-AUC performance.

The project displays the top features based on their permutation importance.

## 📉 Visualization

The project generates a visualization containing:

* Target class distribution
* Cross-validated ROC-AUC comparison
* Top features by permutation importance
* Confusion matrix

This provides a visual overview of model performance and important features.

## 💾 Model Persistence

After training, the best pipeline and tuned threshold are saved using **Joblib**.

The saved model can later be loaded and used for predictions without repeating the complete training process.

## 📂 Project Structure

```text
Heart-Disease-Classification/
│
├── Data/
│   └── heart_disease.csv
│
├── Models/
│   └── heart_disease_<best_model>.joblib
│
├── Images/
│   └── Figure_1.png
│
├── main.py
├── README.md
└── .gitignore
```

## ▶️ How to Run

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Heart-Disease-Classification
```

### 2. Install dependencies

```bash
pip install pandas numpy scikit-learn scipy xgboost matplotlib kagglehub joblib
```

### 3. Run the project

```bash
python main.py
```

The script downloads the Kaggle dataset, preprocesses the data, trains and compares the models, tunes the best model, evaluates its performance, generates visualizations, and saves the trained model.

## ⚠️ Disclaimer

This project is created for **educational and machine learning purposes**. It is not intended to provide medical diagnosis or replace professional medical advice.

## 👨‍💻 Author

**Muhammad Ali**

BS Artificial Intelligence Student

---

⭐ If you found this project useful, consider giving the repository a star!
