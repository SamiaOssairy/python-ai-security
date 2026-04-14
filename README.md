

# Heart Disease Prediction System

Python, Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn

This project implements a comprehensive heart disease prediction pipeline using the UCI Heart Disease dataset. It covers all stages from data preprocessing to advanced machine learning and evaluation.

## Key Features & Workflow

• **Data Preprocessing:**
   - Handles missing values (mean/mode imputation)
   - Drops irrelevant or highly null columns
   - Removes outliers using Z-score
   - Encodes categorical variables (Label Encoding, manual mapping)
   - Scales features using MinMaxScaler and StandardScaler

• **Dimensionality Reduction:**
   - Applies Principal Component Analysis (PCA) for feature reduction and visualization

• **Class Imbalance Handling:**
   - Uses SMOTE oversampling and RandomUnderSampler undersampling

• **Supervised Learning:**
   - Implements and compares SVM, Random Forest, and Logistic Regression classifiers
   - Evaluates models with and without PCA
   - Metrics: Accuracy, Precision, Recall, F1-score, Log Loss, Classification Report

• **Unsupervised Learning:**
   - Applies K-Means clustering
   - Uses the Elbow Method for optimal cluster selection
   - Evaluates clusters with Silhouette Score

• **Visualization:**
   - Correlation heatmaps
   - PCA scatter plots
   - Confusion matrices
   - Elbow curve for K-Means

## How to Run
1. Ensure all dependencies are installed:
    - pandas, numpy, scikit-learn, matplotlib, seaborn, imbalanced-learn
2. Place the UCI Heart Disease dataset at the specified path in `code.py` or update the path.
3. Run:
    ```bash
    python code.py
    ```

## Project Structure
- `code.py` — Main script containing all logic
- `README.md` — Project documentation

## Notes
- The code is modular and can be extended for further experiments.
- All results (metrics, plots) are displayed in the console or as pop-up figures.

---
This project demonstrates a full machine learning workflow for medical data, focusing on robust preprocessing, model comparison, and clear evaluation.
