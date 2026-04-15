import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import joblib

# Load data
df = pd.read_csv("heart-disease.csv")

# Split into X and y
X = df.drop("target", axis=1)
y = df["target"]

# Create and fit the model with best parameters from notebook
clf = LogisticRegression(C=0.20433597178569418,
                         solver="liblinear")
clf.fit(X, y)

# Save the model
joblib.dump(clf, "heart_disease_model.joblib")
print("Model trained and saved as heart_disease_model.joblib")