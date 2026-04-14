import pandas as pd
from scipy import stats
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, log_loss, classification_report
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay


#Phase 1
df=pd.read_csv("F:\\UNI\\semester 5\\AI\\sec\\project\\project heart_disease_uci.csv")
pd.set_option('future.no_silent_downcasting', True)

# check for null values
# print(df.isna().sum(axis=0))

# drop columns which has 50% or more null values and id cause it is not important
df = df.drop(columns=['ca', 'thal', 'id', 'dataset'])
# we can also drop dataset cause it will not affect on classification

# fill numeric null values with mean
df['trestbps'] = df['trestbps'].fillna(df['trestbps'].mean())
df['chol'] = df['chol'].fillna(df['chol'].mean())
df['thalch'] = df['thalch'].fillna(df['thalch'].mean())
df['oldpeak'] = df['oldpeak'].fillna(df['oldpeak'].mean())

# fill non numeric values
df['fbs'] = df['fbs'].fillna(df['fbs'].mode().iloc[0])
df['restecg'] = df['restecg'].fillna(df['restecg'].mode()[0])
df['exang'] = df['exang'].fillna(df['exang'].mode()[0])
# slope has 34% null value
df['slope'] = df['slope'].fillna(df['slope'].mode().iloc[0])

# check for duplicates
# print( df.duplicated().sum()) # there is no duplicates

# print null values after update
# print(df.isna().sum(axis=0))
# print(df.to_string())

# print(df.to_string())

# in case we need to drop outlayers
numerical = df.select_dtypes(include=["float64", "int64"]).columns
columns_to_delete = ["num"]
numerical_zscores = [col for col in numerical if col not in columns_to_delete]
z = stats.zscore(df[numerical_zscores])
outliers = (z > 3).any(axis=1)
df = df[~outliers]

# label encoder for non numeric values
df['gender'] = df['gender'].replace({'Male': 1, 'Female': 0}).astype(int)

df['cp'] = df['cp'].replace({
    'typical angina': 0,
    'atypical angina': 1,
    'non-anginal': 2,
    'asymptomatic': 3
}).astype(int)

df['restecg'] = df['restecg'].replace({
    'normal': 0,
    'st-t abnormality': 1,
    'lv hypertrophy': 2
}).astype(int)

df['slope'] = df['slope'].replace({
    'upsloping': 0,
    'flat': 1,
    'downsloping': 2
}).astype(int)

encoder = LabelEncoder()
# df['dataset'] = encoder.fit_transform(df['dataset'])
df['fbs'] = encoder.fit_transform(df['fbs'])
df['exang'] = encoder.fit_transform(df['exang'])

df['num'] = df['num'].replace({
    0: 0,
    1: 1,
    2: 1,
    4: 1,
    3: 1
}).astype(int)

#print(df)

# data scaling for numeric values
scaler = MinMaxScaler()
scaler = MinMaxScaler()
numeric = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak']
df[numeric] = scaler.fit_transform(df[numeric])

# PCA
#  excluding 'num' cause it is not part of feature set
features = df.drop(columns=['num']).values
target = df['num'].values
# Apply PCA
pca = PCA(n_components=2)  # Choose 2 components for visualization or more as needed

# focuse on the most important patterns in the data
pca_features = pca.fit_transform(features)

# Create a new DataFrame with the PCA-transformed features
pca_df = pd.DataFrame(data=pca_features, columns=['PC1', 'PC2'])
pca_df['Target'] = target

# shows the percentage of the dataset's information
#print(pca.explained_variance_ratio_)

#  PCA results
plt.figure(figsize=(8, 6))
for class_value in pca_df['Target'].unique():
    plt.scatter(
        pca_df.loc[pca_df['Target'] == class_value, 'PC1'],
        pca_df.loc[pca_df['Target'] == class_value, 'PC2'],
        label=f"Class {class_value}",
        alpha=0.6
    )
plt.title("PCA Visualization")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend()
plt.show()

################################################################
# balanced or imbalanced

X = df.drop('num', axis=1)
y = df['num']

# over sampling
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# print after over sampling
#print(pd.Series(y_res).value_counts())

# under sampling
under_sampler = RandomUnderSampler(random_state=42)
X_res_under, y_res_under = under_sampler.fit_resample(X, y)

# print after under sampling
#print(pd.Series(y_res_under).value_counts())

pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_res)

# Check the shape of the new data after PCA
#print(X_pca.shape)

########################################################
# correlation and visualization
correlation_matrix = df.corr()
plt.figure(figsize=(12, 8))

sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', cbar=True, square=True)
plt.title("Heart Disease")
plt.show()
#print(df)

correlation_matrix = correlation_matrix.abs()
uppertriangle = np.triu(np.ones(correlation_matrix.shape), k=1)
correlation_matrix = correlation_matrix.where(uppertriangle == 1)

redundant = []

for column in correlation_matrix.columns:
    if any(correlation_matrix[column] > 0.8):
        redundant.append(column)

df.drop(columns=redundant, inplace=True)

##########################################################################################################
#Phase 2
# Supervised learning
df.columns = ['age', 'gender', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalch', 'exang', 'oldpeak', 'slope', 'num']

features = df.drop(columns=['num'])  # drop the target column
target = df['num']  # target: 'num' column

# Standardize features for better performance
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)
#X_scaled = pd.DataFrame(X_scaled)

pca = PCA(n_components=0.95)  # Retain 95% of the variance
X_pca = pca.fit_transform(X_scaled)

#Without PCA
# Split dataset into training and validation sets (80/20 split)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, target, test_size=0.2, random_state=42)

# support vector machine SVM
print(" Without PCA ")
svm = SVC()  # initializes a Support Vector Classifier (SVC) from the scikit-learn library.
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)
accuracy = accuracy_score(y_test, svm_pred)
#print(f'SVM Accuracy =  {accuracy}')
# Print results
print(f'SVM Accuracy without PCA: {accuracy * 100:.2f}%')

# Random Forest
rf = RandomForestClassifier()
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
accuracy = accuracy_score(y_test, rf_pred)
#print(f'Random Forest Accuracy = {accuracy}')
print(f'Random Forest Accuracy without PCA: {accuracy * 100:.2f}%')

# Initialize Logistic Regression classifier
logreg = LogisticRegression()
logreg.fit(X_train, y_train)  # Train the classifier
y_pred = logreg.predict(X_test)  # Predict on the test set
# Evaluate the performance
accuracy = accuracy_score(y_test, y_pred)
#print(f'Logistic Regression Accuracy = {accuracy}')
print(f'Logistic Regression Accuracy without PCA: {accuracy * 100:.2f}%')

#With PCA
X_trainPCA, X_testPCA, y_trainPCA, y_testPCA = train_test_split(X_pca, target, test_size=0.2, random_state=42)

print("\n With PCA ")
# support vector machine SVM
svm_model=SVC(kernel="rbf", C=1, gamma="scale")
svm_model.fit(X_trainPCA,y_trainPCA)
svm_predP = svm_model.predict(X_testPCA)
accuracy = accuracy_score(y_testPCA, svm_predP)
print(f'SVM Accuracy with PCA:  {accuracy * 100:.2f}%' )

# Random Forest
rf_model=RandomForestClassifier(random_state=42, n_estimators=100)
rf_model.fit(X_trainPCA,y_trainPCA)
rf_predP=rf_model.predict(X_testPCA)
accuracy=accuracy_score(y_testPCA, rf_predP)
print(f'Random Forest Accuracy with PCA:  {accuracy * 100:.2f}%' )

#Logistic Regression
logreg_pca = LogisticRegression()
logreg_pca.fit(X_trainPCA, y_trainPCA)  # Train the classifier
logreg_predP = logreg_pca.predict(X_testPCA)  # Predict on the test set
# Evaluate the performance
accuracy = accuracy_score(y_testPCA, logreg_predP)
print(f'Logistic Regression Accuracy with PCA: {accuracy * 100:.2f}%')


# Unsupervised learning
# Split dataset into training and validation sets (80/20 split)
X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

# Scale the data using MinMaxScaler
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Elbow Method: Identify the optimal number of clusters
inertia = []  # List to store inertia values
k_range = range(1, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_train_scaled)
    inertia.append(kmeans.inertia_)

# Plot the Elbow Curve
plt.figure(figsize=(8, 5))
plt.plot(k_range, inertia, marker='o', linestyle='--', color='b')
plt.title('Elbow Method for Optimal k')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.grid()
plt.show()

# Select the optimal k based on the elbow plot
optimal_k = 5  # Replace with the elbow point observed in the plot

# Train the K-Means model with the optimal number of clusters
kmeans_final = KMeans(n_clusters=optimal_k, random_state=42)
kmeans_final.fit(X_train_scaled)

# Predict cluster assignments for the validation set
clusters = kmeans_final.predict(X_test_scaled)

# Print the cluster assignments for the validation set
print(f"Cluster assignments for validation data:\n{clusters}")
silhouette_avg = silhouette_score(X_test_scaled, clusters)
print(f"Silhouette Score for K-Means clustering (k={optimal_k}): {silhouette_avg}")




# Initialize models
models = {
    "SVM": SVC(),
    "Random Forest": RandomForestClassifier(),
    "Logistic Regression": LogisticRegression(max_iter=1000)
}

def evaluate_models(X_train, X_test, y_train, y_test, message):
    print(f"\n{message}")
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"{name} Accuracy: {accuracy * 100:.2f}%")

# Evaluate models before any sampling
evaluate_models(X_train, X_test, y_train, y_test, "Before Sampling")

# Apply SMOTE
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_train, y_train)
evaluate_models(X_res, X_test, y_res, y_test, "After SMOTE Oversampling")

# Apply RandomUnderSampler
under_sampler = RandomUnderSampler(random_state=42)
X_res_under, y_res_under = under_sampler.fit_resample(X_train, y_train)
evaluate_models(X_res_under, X_test, y_res_under, y_test, "After Undersampling")

#########################################################################################################
#phase 3

# Confusion matrix for SVM predictions
#cm = confusion_matrix(y_test, svm_pred)
#sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Disease', 'Disease'], yticklabels=['No Disease', 'Disease'])
#plt.xlabel('Predicted')
#plt.ylabel('Actual')
#plt.title('Confusion Matrix for SVM')
#plt.show()


# Function to plot confusion matrix
def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Disease', 'Disease'])
    disp.plot(cmap='Blues', values_format='d')
    plt.title(f'Confusion Matrix for {model_name}')
    plt.show()


# Evaluate confusion matrix for each model
for model_name, model in models.items():
    print(f"\nEvaluating Confusion Matrix for {model_name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    plot_confusion_matrix(y_test, y_pred, model_name)

    # Print classification report
    print(f"Classification Report for {model_name}:\n")
    print(classification_report(y_test, y_pred))


# Assuming y_test is the true labels and y_pred are the predictions from your model
# For probabilistic classifiers (like Logistic Regression, Random Forest), we use predict_proba for log loss

def evaluate_model(y_test, y_pred, y_pred_proba=None):
    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.2f}")

    # Precision
    precision = precision_score(y_test, y_pred, average='binary')  # Use 'weighted' or 'macro' for multiclass
    print(f"Precision: {precision:.2f}")

    # Recall
    recall = recall_score(y_test, y_pred, average='binary')
    print(f"Recall: {recall:.2f}")

    # F1-Score
    f1 = f1_score(y_test, y_pred, average='binary')
    print(f"F1-Score: {f1:.2f}")

    # Log Loss (only if probabilities are available)
    if y_pred_proba is not None:
        loss = log_loss(y_test, y_pred_proba)
        print(f"Log Loss: {loss:.2f}")

    # Classification Report (Optional for detailed metrics)
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))


# Evaluate models with the existing evaluate_model function
for model_name, model in models.items():
    print(f"\nEvaluating {model_name}...")
    # Fit the model
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # For probabilistic models (if available)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    # Call the evaluate_model function
    print(f"\nMetrics for {model_name}:")
    evaluate_model(y_test, y_pred, y_pred_proba=y_pred_proba)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, log_loss, classification_report


# Function to evaluate models with metrics including log loss
def evaluate_model_with_loss(y_test, y_pred, y_pred_proba=None, model_name="Model"):
    print(f"\nEvaluation for {model_name}:")

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.2f}")

    # Precision
    precision = precision_score(y_test, y_pred, average='binary')  # Use 'weighted' or 'macro' for multiclass
    print(f"Precision: {precision:.2f}")

    # Recall
    recall = recall_score(y_test, y_pred, average='binary')
    print(f"Recall: {recall:.2f}")

    # F1-Score
    f1 = f1_score(y_test, y_pred, average='binary')
    print(f"F1-Score: {f1:.2f}")

    # Log Loss (only if probabilities are available)
    if y_pred_proba is not None:
        loss = log_loss(y_test, y_pred_proba)
        print(f"Log Loss: {loss:.2f}")

    # Classification Report (Optional for detailed metrics)
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))


# Evaluate each supervised learning model with the updated function
for model_name, model in models.items():
    print(f"\nEvaluating {model_name}...")

    # Train the model
    model.fit(X_train, y_train)

    # Predict labels
    y_pred = model.predict(X_test)

    # Predict probabilities for log loss if supported
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    # Call the evaluation function
    evaluate_model_with_loss(y_test, y_pred, y_pred_proba=y_pred_proba, model_name=model_name)

# Example usage
# For models like Logistic Regression or Random Forest that provide predict_proba
# y_pred_proba = model.predict_proba(X_test)[:, 1]  # Assuming binary classification
# y_pred = model.predict(X_test)

# For demonstration (replace with actual values):
# evaluate_model(y_test, y_pred, y_pred_proba=y_pred_proba)

# If predict_proba is not available, just pass None for y_pred_proba
# evaluate_model(y_test, y_pred)
