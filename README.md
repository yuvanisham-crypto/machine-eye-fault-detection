# Machine Eye — Ensemble Fault Detection System

An ensemble machine learning system for industrial motor fault detection using vibration, temperature, and current sensor data. Classifies specific fault types (ball bearing wear, inner race fault, outer race fault) using a Random Forest + XGBoost ensemble, integrated with IoT sensors, Flask, and MySQL.

🏆 1st Prize — Kanal 2k26

## Problem Statement
Unplanned motor failure causes costly downtime in industrial settings. Machine Eye analyzes real-time sensor signals to detect and classify bearing faults before they cause catastrophic failure, enabling predictive maintenance.

## Dataset
[CWRU Bearing Fault Dataset](https://www.kaggle.com/datasets/brjapon/cwru-bearing-datasets) — 2300 labeled samples across 10 fault classes (Ball, Inner Race, Outer Race faults at multiple defect sizes, plus Normal baseline).

## Architecture
- **Random Forest**: Captures non-linear feature interactions across statistical sensor features
- **XGBoost**: Gradient-boosted trees for high-precision fault classification
- **Ensemble strategy**: Soft voting (averaged class probabilities) combining both models

**Features used**: max, min, mean, standard deviation, RMS, skewness, kurtosis (extracted from vibration/current/temperature signal windows)

## Results

| Model | Accuracy |
|---|---|
| Random Forest | ~93% |
| XGBoost | ~94% |
| **Ensemble (RF + XGBoost)** | **94.78%** |

Weighted avg precision/recall/F1: 0.95 across all 10 fault classes.

## Tech Stack
Python, scikit-learn, XGBoost, Flask, MySQL, IoT (ESP32/sensors)

## Project Structure
