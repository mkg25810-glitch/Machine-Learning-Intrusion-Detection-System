# ==============================
# Intrusion Detection System
# Advanced IDS using XGBoost
# ==============================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from xgboost import XGBClassifier

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

from sklearn.model_selection import cross_val_score

# ==============================
# Dataset Column Names
# ==============================

columns = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes',
    'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
    'num_failed_logins', 'logged_in', 'num_compromised',
    'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files',
    'num_outbound_cmds', 'is_host_login', 'is_guest_login',
    'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
    'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'label', 'difficulty'
]

# ==============================
# Load Dataset
# ==============================

train_data = pd.read_csv(
    'dataset/KDDTrain+.txt',
    names=columns
)

test_data = pd.read_csv(
    'dataset/KDDTest+.txt',
    names=columns
)

print("\n✅ Dataset Loaded Successfully")

# ==============================
# Convert Labels
# ==============================

train_data['label'] = train_data['label'].apply(
    lambda x: 'normal' if x == 'normal' else 'attack'
)

test_data['label'] = test_data['label'].apply(
    lambda x: 'normal' if x == 'normal' else 'attack'
)

# ==============================
# Remove Weak Features
# ==============================

drop_columns = [
    'num_outbound_cmds',
    'is_host_login'
]

train_data.drop(
    drop_columns,
    axis=1,
    inplace=True
)

test_data.drop(
    drop_columns,
    axis=1,
    inplace=True
)

# ==============================
# One-Hot Encoding
# ==============================

combined_data = pd.concat(
    [train_data, test_data],
    ignore_index=True
)

combined_data = pd.get_dummies(
    combined_data,
    columns=['protocol_type', 'service', 'flag']
)

# ==============================
# Split Train and Test Again
# ==============================

train_size = len(train_data)

train_data = combined_data.iloc[:train_size].copy()
test_data = combined_data.iloc[train_size:].copy()

# ==============================
# Encode Output Labels
# ==============================

label_encoder = LabelEncoder()

train_data.loc[:, 'label'] = label_encoder.fit_transform(
    train_data['label']
)

test_data.loc[:, 'label'] = label_encoder.transform(
    test_data['label']
)

# ==============================
# Features and Labels
# ==============================

X_train = train_data.drop(
    ['label', 'difficulty'],
    axis=1
)

joblib.dump(
    X_train.columns.tolist(),
    'models/feature_names.pkl'
)

y_train = train_data['label']

X_test = test_data.drop(
    ['label', 'difficulty'],
    axis=1
)

y_test = test_data['label']

# Convert labels to integer
y_train = y_train.astype(int)
y_test = y_test.astype(int)

# ==============================
# Train XGBoost Model
# ==============================

print("\n⏳ Training Advanced IDS Model...")

model = XGBClassifier(
    n_estimators=200,
    max_depth=8,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='logloss',
    n_jobs=-1
)

model.fit(X_train, y_train)

print("✅ Model Trained Successfully")

# ==============================
# Cross Validation Accuracy
# ==============================

scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=5
)

print(
    f"\n📊 Cross Validation Accuracy: "
    f"{scores.mean() * 100:.2f}%"
)

# ==============================
# Training Accuracy
# ==============================

train_pred = model.predict(X_train)

train_accuracy = accuracy_score(
    y_train,
    train_pred
)

print(
    f"\n📈 Training Accuracy: "
    f"{train_accuracy * 100:.2f}%"
)

# ==============================
# Test Predictions
# ==============================

y_pred = model.predict(X_test)

# ==============================
# Test Accuracy
# ==============================

test_accuracy = accuracy_score(
    y_test,
    y_pred
)

print(
    f"\n🎯 Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

# ==============================
# Classification Report
# ==============================

print("\n📊 Classification Report:\n")

print(
    classification_report(
        y_test,
        y_pred
    )
)

# ==============================
# Confusion Matrix
# ==============================

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title('Intrusion Detection Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')

plt.show()

# ==============================
# ROC Curve
# ==============================

y_prob = model.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_prob
)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f'AUC = {roc_auc:.2f}'
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle='--'
)

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')

plt.title('ROC Curve')

plt.legend()

plt.show()

# ==============================
# Feature Importance Graph
# ==============================

feature_importance = model.feature_importances_

feature_names = X_train.columns

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': feature_importance
})

importance_df = importance_df.sort_values(
    by='Importance',
    ascending=False
).head(10)

plt.figure(figsize=(10, 6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=importance_df
)

plt.title('Top 10 Important Features')

plt.show()

# ==============================
# Save Model
# ==============================

joblib.dump(
    model,
    'models/ids_model.pkl'
)

print("\n✅ Model Saved Successfully")

# ==============================
# Final Message
# ==============================

print(
    "\n🚀 Advanced IDS System Completed Successfully"
)