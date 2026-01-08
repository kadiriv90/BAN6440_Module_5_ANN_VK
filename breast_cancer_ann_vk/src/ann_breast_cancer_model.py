# ===================================================
# ANN-Based Breast Cancer Diagnosis with Model Improvements
# ===================================================
# This program builds an Artificial Neural Network (ANN) to classify breast tumors
# as malignant (cancerous) or benign (non-cancerous) using breast cancer measurement data.
# The code implements several model improvements for better performance and reliability.

# -------- Step 0: Install Required Libraries (if missing) --------
# Machine learning and data analysis require certain Python packages.
# This section ensures that all required packages are installed before running the program.

import sys
import subprocess

def install(package):
    """
    Installs a Python package using pip if it is not already installed.
    """
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# List of required packages for this program
required_packages = ["pandas", "numpy", "tensorflow", "scikit-learn", "matplotlib", "seaborn"]

# Loop through packages and install any missing
for pkg in required_packages:
    try:
        __import__(pkg)
    except ImportError:
        print(f"Installing {pkg} ...")
        install(pkg)

# -------- Step 1: Import Required Libraries --------
# Import necessary libraries for data handling, modeling, evaluation, and visualization.
import pandas as pd                 # For working with structured data (tables)
import numpy as np                  # For numerical operations and arrays
import matplotlib.pyplot as plt     # For creating plots
import seaborn as sns               # For enhanced visualizations like heatmaps
from sklearn.model_selection import train_test_split, StratifiedKFold  # Splitting and cross-validation
from sklearn.preprocessing import StandardScaler                          # Standardizing feature ranges
from sklearn.impute import SimpleImputer                                   # Handling missing values
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight               # For imbalanced dataset handling
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras import regularizers

# -------- Step 2: Load and Preprocess Data --------
# Load the breast cancer dataset from a CSV file.
df = pd.read_csv(r"C:\Users\User\Downloads\BAN6440 Module 5\breast_cancer_ann_vk\data\cancer_data.csv")

# Remove irrelevant columns that don't provide predictive value.
df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")

# Convert diagnosis labels into numeric form for model processing.
# Malignant = 1, Benign = 0
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

# Separate the dataset into features (X) and target label (y)
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# Handle missing values by replacing them with the mean of each feature
imputer = SimpleImputer(strategy="mean")
X_imputed = imputer.fit_transform(X)

# Handle extreme outliers using the Interquartile Range (IQR)
Q1 = np.percentile(X_imputed, 25, axis=0)
Q3 = np.percentile(X_imputed, 75, axis=0)
IQR = Q3 - Q1
X_clipped = np.clip(X_imputed, Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

# Standardize features to have zero mean and unit variance
# This ensures features are on a comparable scale for the neural network
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_clipped)

# Split data into training and testing sets (80% train, 20% test)
# Stratify ensures the proportion of malignant and benign cases is preserved
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# -------- Step 3: Build and Train Baseline Model --------
# The baseline model is a simple ANN without regularization or class weighting.

baseline_model = Sequential([
    Dense(32, activation="relu", input_shape=(X_train.shape[1],)),  # First hidden layer with 32 neurons
    Dropout(0.3),                                                   # Dropout prevents overfitting
    Dense(16, activation="relu"),                                    # Second hidden layer with 16 neurons
    Dropout(0.2),
    Dense(1, activation="sigmoid")                                   # Output layer for binary classification
])

# Compile the model with binary cross-entropy loss and Adam optimizer
baseline_model.compile(
    optimizer=Adam(0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Train the baseline model
baseline_model.fit(
    X_train, y_train,
    validation_split=0.2,   # Use 20% of training data for validation
    epochs=50,
    batch_size=16,
    verbose=1
)

# Make predictions on the test set
y_pred_prob_baseline = baseline_model.predict(X_test)
y_pred_baseline = (y_pred_prob_baseline > 0.5).astype(int).flatten()  # Threshold of 0.5

# Evaluate baseline model performance
accuracy = accuracy_score(y_test, y_pred_baseline)
precision = precision_score(y_test, y_pred_baseline)
recall = recall_score(y_test, y_pred_baseline)
f1 = f1_score(y_test, y_pred_baseline)
conf_matrix_base = confusion_matrix(y_test, y_pred_baseline)

# -------- Step 4: Implement Model Improvements --------
# Improvements implemented:
# 1. Early stopping to prevent overfitting
# 2. L2 regularization to reduce complexity
# 3. Class weighting to handle imbalanced classes
# 4. Threshold tuning to optimize recall
# 5. Stratified K-fold cross-validation for robust evaluation

# Compute class weights to give more importance to malignant cases
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)
class_weights = dict(enumerate(class_weights))

# Prepare 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Store metrics for each fold
metrics_list = []

# Loop through each fold for cross-validation
for fold, (train_index, val_index) in enumerate(skf.split(X_scaled, y)):
    X_train_fold, X_val_fold = X_scaled[train_index], X_scaled[val_index]
    y_train_fold, y_val_fold = y.iloc[train_index], y.iloc[val_index]

    # Build improved model with L2 regularization
    model = Sequential([
        Dense(32, activation="relu", input_shape=(X_train_fold.shape[1],),
              kernel_regularizer=regularizers.l2(0.001)),  # L2 regularization
        Dropout(0.3),
        Dense(16, activation="relu", kernel_regularizer=regularizers.l2(0.001)),
        Dropout(0.2),
        Dense(1, activation="sigmoid")
    ])

    # Compile improved model
    model.compile(optimizer=Adam(0.001), loss="binary_crossentropy", metrics=["accuracy"])

    # Early stopping to halt training when validation loss stops improving
    early_stop = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

    # Train model on fold
    model.fit(
        X_train_fold, y_train_fold,
        validation_split=0.2,
        epochs=100,
        batch_size=16,
        callbacks=[early_stop],
        class_weight=class_weights,
        verbose=0
    )

    # Threshold tuning to maximize F1-score on validation fold
    y_val_pred_prob = model.predict(X_val_fold)
    best_thresh, best_f1 = 0.5, 0
    for thresh in np.arange(0.1, 0.9, 0.01):
        y_val_pred_temp = (y_val_pred_prob > thresh).astype(int).flatten()
        f1_val = f1_score(y_val_fold, y_val_pred_temp)
        if f1_val > best_f1:
            best_f1 = f1_val
            best_thresh = thresh

    # Predict using the best threshold
    y_val_pred = (y_val_pred_prob > best_thresh).astype(int).flatten()

    # Calculate metrics for this fold
    metrics_list.append({
        "accuracy": accuracy_score(y_val_fold, y_val_pred),
        "precision": precision_score(y_val_fold, y_val_pred),
        "recall": recall_score(y_val_fold, y_val_pred),
        "f1": f1_score(y_val_fold, y_val_pred),
        "conf_matrix": confusion_matrix(y_val_fold, y_val_pred)
    })

# Aggregate metrics across folds
accuracy_improved = np.mean([m["accuracy"] for m in metrics_list])
precision_improved = np.mean([m["precision"] for m in metrics_list])
recall_improved = np.mean([m["recall"] for m in metrics_list])
f1_improved = np.mean([m["f1"] for m in metrics_list])

# Aggregate confusion matrices
conf_matrix_improved = np.sum([m["conf_matrix"] for m in metrics_list], axis=0)

# -------- Step 5: Compare Baseline vs Improved Model --------
metrics_comparison = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
    "Baseline": [accuracy, precision, recall, f1],
    "Improved": [accuracy_improved, precision_improved, recall_improved, f1_improved]
})
metrics_comparison["Improvement"] = metrics_comparison["Improved"] - metrics_comparison["Baseline"]

# Print metrics comparison
print("\nBaseline vs Improved Model Metrics")
print(metrics_comparison)

# -------- Step 6: Visual Comparison --------
# Bar chart of performance metrics
plt.figure(figsize=(8,5))
bar_width = 0.35
index = np.arange(len(metrics_comparison))
plt.bar(index, metrics_comparison["Baseline"], bar_width, label="Baseline")
plt.bar(index + bar_width, metrics_comparison["Improved"], bar_width, label="Improved")
plt.xlabel("Metrics")
plt.ylabel("Score")
plt.title("Baseline vs Improved Model Performance")
plt.xticks(index + bar_width/2, metrics_comparison["Metric"])
plt.ylim(0, 1.05)
plt.legend()
plt.tight_layout()
plt.show()

# Confusion matrices side by side
fig, axes = plt.subplots(1, 2, figsize=(12,5))
sns.heatmap(conf_matrix_base, annot=True, fmt="d", cmap="Blues", ax=axes[0])
axes[0].set_title("Baseline Confusion Matrix")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")
sns.heatmap(conf_matrix_improved, annot=True, fmt="d", cmap="Greens", ax=axes[1])
axes[1].set_title("Improved Confusion Matrix (Aggregated)")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")
plt.tight_layout()
plt.show()
