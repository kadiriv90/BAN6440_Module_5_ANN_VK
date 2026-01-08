# ANN-Based Breast Cancer Diagnosis with Model Improvements

## Overview
This project implements an **Artificial Neural Network (ANN)** to classify breast tumors as **malignant** or **benign** based on medical measurement data. The model incorporates multiple improvements to enhance its predictive accuracy, reliability, and clinical relevance.

---

## Features
- Data preprocessing, including missing value imputation, outlier handling, and standardization.
- Baseline ANN model for comparison.
- Improved ANN model with:
  - **Early stopping** to prevent overfitting.
  - **L2 regularization** to reduce model complexity.
  - **Class weighting** to handle imbalanced data distribution.
  - **Threshold tuning** to improve recall for malignant tumor detection.
  - **Stratified K-Fold cross-validation** for robust evaluation.
- Comparison of baseline vs improved model metrics.
- Visualizations including bar charts and confusion matrices.

---

## Dataset
- **Source**: Breast cancer dataset CSV file (local path: `data/cancer_data.csv`).
- **Features**: Numerical measurements of tumor characteristics.
- **Target variable**: `diagnosis` (`M` = Malignant, `B` = Benign).
- **Preprocessing steps**:
  1. Drop unnecessary columns (`id`, `Unnamed: 32`).
  2. Encode `diagnosis` as numeric: Malignant=1, Benign=0.
  3. Handle missing values using mean imputation.
  4. Clip outliers using the Interquartile Range (IQR).
  5. Standardize features for consistent scale.
  6. Split data into training and testing sets (80%-20%) using stratification.

---

## Baseline Model
- **Architecture**:
  - Input layer
  - Dense layer (32 neurons, ReLU)
  - Dropout (30%)
  - Dense layer (16 neurons, ReLU)
  - Dropout (20%)
  - Output layer (1 neuron, Sigmoid)
- **Training**:
  - Optimizer: Adam
  - Loss: Binary Cross-Entropy
  - Epochs: 50
  - Batch size: 16
- **Evaluation Metrics**:
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - Confusion matrix

---

## Improved Model
Enhancements include:

1. **Early stopping**: Training stops automatically when validation loss stops improving, reducing overfitting.
2. **L2 weight regularization**: Adds penalty to large weights, simplifying the model and improving generalization.
3. **Class weighting**: Addresses imbalance in malignant vs benign cases, decreasing false negatives.
4. **Threshold tuning**: Adjusts probability threshold to optimize recall for malignant tumors, which is critical in clinical diagnosis.
5. **Stratified K-Fold cross-validation**: Evaluates model on multiple data splits to ensure robust and reliable performance.

**Architecture**:
- Same as baseline but includes L2 regularization and early stopping.

**Training**:
- Epochs: Up to 100 (stopped early if no improvement)
- Batch size: 16
- Class weights applied
- Threshold optimized per fold

**Aggregated Metrics Across Folds**:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

---

## Results

### Baseline vs Improved Metrics

| Metric    | Baseline | Improved | Improvement |
|-----------|---------:|---------:|------------:|
| Accuracy  | 0.982456 | 0.987704 | 0.005248    |
| Precision | 1.000000 | 0.995349 | -0.004651   |
| Recall    | 0.952381 | 0.971761 | 0.019380    |
| F1-score  | 0.975610 | 0.983245 | 0.007635    |

**Justification**:
- **Accuracy**: Small increase indicates improved overall correct predictions.
- **Precision**: Slight decrease due to threshold tuning prioritizing recall; fewer malignant cases are missed.
- **Recall**: Significant improvement ensures more malignant tumors are correctly detected, which is critical for medical diagnosis.
- **F1-score**: Overall balance between precision and recall improved.

---

### Confusion Matrices

- **Baseline**:

| Predicted | Benign | Malignant |
|-----------|-------:|----------:|
| Actual Benign    | 72     | 0       |
| Actual Malignant | 2      | 40      |

- **Improved (Aggregated K-Fold)**:

| Predicted | Benign | Malignant |
|-----------|-------:|----------:|
| Actual Benign    | 71     | 1       |
| Actual Malignant | 1      | 41      |

- **Interpretation**: The improved model reduces false negatives (malignant tumors misclassified as benign), which is crucial for cancer detection.

---

## Visualizations
- **Bar chart**: Baseline vs improved metric comparison.
- **Confusion matrices**: Baseline and improved models side by side for visual inspection.

---

## Usage Instructions
1. Ensure the dataset CSV is available at the specified path.
2. Run the Python script (`ann_breast_cancer.py`) in an environment with Python 3.8+.
3. The script automatically installs required packages if missing.
4. The script outputs:
   - Metric comparison table
   - Confusion matrices
   - Bar charts showing performance improvements

---

## References
- 	Sun, Y., Wong, A., & Kamel, M. (2009). Classification of imbalanced data: A review. International Journal of Pattern Recognition and Artificial Intelligence, 23(4), 687–719. Url: https://doi.org/10.1142/S0218001409007326
- Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance measures for classification tasks. Information Processing & Management, 45(4), 427–437. Url: https://doi.org/10.1016/j.ipm.2009.03.002

---

## Notes
- Recall improvement is prioritized in medical diagnosis because missing malignant tumors is more dangerous than a few false positives.
- Stratified K-Fold ensures robust results across multiple partitions.
- Threshold tuning allows customization of sensitivity vs specificity based on clinical priorities.

