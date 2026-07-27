from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load trained models
rf_model = joblib.load('random_forest_model.pkl')
xgb_model = joblib.load('xgboost_model.pkl')
label_encoder = joblib.load('label_encoder.pkl')

FEATURE_NAMES = ['max', 'min', 'mean', 'sd', 'rms', 'skewness', 'kurtosis']

@app.route('/')
def home():
    return jsonify({
        "message": "Machine Eye Fault Detection API",
        "status": "running",
        "endpoints": {
            "/predict": "POST - send sensor features to get fault prediction"
        }
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Expecting: {"features": [max, min, mean, sd, rms, skewness, kurtosis, ...]}
        features = np.array(data['features']).reshape(1, -1)
        
        # Get predictions from both models
        rf_pred = rf_model.predict_proba(features)
        xgb_pred = xgb_model.predict_proba(features)
        
        # Soft voting ensemble
        ensemble_pred = (rf_pred + xgb_pred) / 2
        predicted_class_idx = np.argmax(ensemble_pred)
        confidence = float(np.max(ensemble_pred))
        
        fault_type = label_encoder.inverse_transform([predicted_class_idx])[0]
        
        return jsonify({
            "fault_type": fault_type,
            "confidence": round(confidence, 4),
            "status": "success"
        })
        
    except Exception as e:
        return jsonify({"error": str(e), "status": "failed"}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
