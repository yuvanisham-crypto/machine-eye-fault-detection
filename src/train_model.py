"""
Machine Eye — Ensemble Fault Detection Training Script
Trains Random Forest + XGBoost on CWRU Bearing Dataset features
Dataset: brjapon/cwru-bearing-datasets (Kaggle)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
import joblib

def load_data(csv_path):
    """Load CWRU bearing feature dataset"""
    df = pd.read_csv(csv_path)
    X = df.iloc[:, :-1]  # sensor-derived statistical features
    y_raw = df.iloc[:, -1]  # fault type label (e.g. Ball_007_1, IR_014_1, Normal_1)
    
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    return X, y, le

def train_models(X_train, y_train):
    """Train Random Forest and XGBoost classifiers"""
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    
    xgb = XGBClassifier(n_estimators=200, random_state=42, eval_metric='mlogloss')
    xgb.fit(X_train, y_train)
    
    return rf, xgb

def build_ensemble(rf, xgb, X_train, y_train):
    """Combine models via soft voting"""
    ensemble = VotingClassifier(
        estimators=[('rf', rf), ('xgb', xgb)],
        voting='soft'
    )
    ensemble.fit(X_train, y_train)
    return ensemble

def evaluate(model, X_test, y_test, label_encoder, name="Model"):
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(f"\n{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, pred, target_names=label_encoder.classes_))
    return acc

if __name__ == "__main__":
    # Update this path to your dataset location
    CSV_PATH = "feature_time_48k_2048_load_1.csv"
    
    X, y, le = load_data(CSV_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    rf, xgb = train_models(X_train, y_train)
    ensemble = build_ensemble(rf, xgb, X_train, y_train)
    
    evaluate(rf, X_test, y_test, le, "Random Forest")
    evaluate(xgb, X_test, y_test, le, "XGBoost")
    evaluate(ensemble, X_test, y_test, le, "Ensemble (RF + XGBoost)")
    
    # Save models
    joblib.dump(rf, 'random_forest_model.pkl')
    joblib.dump(xgb, 'xgboost_model.pkl')
    joblib.dump(le, 'label_encoder.pkl')
    print("\nModels saved successfully.")
