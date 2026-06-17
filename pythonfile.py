"""
Hands-On Assignment 4
Fraud Detection using PyOD AutoEncoder

Author: 
Sagar Thapa
Course: Deep Learning
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pyod.models.auto_encoder import AutoEncoder
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score
# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

df = pd.read_csv("creditcard.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# --------------------------------------------------
# Feature Selection
# --------------------------------------------------

X = df.drop("Class", axis=1)
y = df["Class"]

# --------------------------------------------------
# Data Scaling
# --------------------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# --------------------------------------------------
# Train-Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# --------------------------------------------------
# AutoEncoder Model
# --------------------------------------------------

clf = AutoEncoder(
    hidden_neuron_list=[64, 32, 32, 64],
    epoch_num=20,
    batch_size=32,
    contamination=0.001,
    verbose=1
)

# --------------------------------------------------
# Train Model
# --------------------------------------------------

clf.fit(X_train)

# --------------------------------------------------
# Predictions
# --------------------------------------------------

y_pred = clf.predict(X_test)

# --------------------------------------------------
# Evaluation
# --------------------------------------------------

print("\nClassification Report")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

auc = roc_auc_score(y_test, y_pred)

print("\nROC-AUC Score:", auc)

# --------------------------------------------------
# Reconstruction Error
# --------------------------------------------------

scores = clf.decision_function(X_test)

print("\nTop Anomaly Scores")
print(scores[:10])

print("\nFraud Detection Completed Successfully")