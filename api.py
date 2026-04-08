# api.py — Production-ready PhishShield API

import os
import joblib
import pandas as pd
from scipy.sparse import hstack
from urllib.parse import urlparse
from flask import Flask, request, jsonify
from flask_cors import CORS

from feature_extractor import generate_features

# --- Flask App ---
app = Flask(__name__)
CORS(app)

# --- Load Model (once at startup) ---
# joblib.load is sensitive to scikit-learn version.
# The .pkl must be loaded with the same sklearn version it was saved with.
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'advanced_phishing_model.pkl')

try:
    print("Loading model and assets...")
    model_data = joblib.load(MODEL_PATH)
    model = model_data['model']
    tfidf_vectorizer = model_data['tfidf_vectorizer']
    rule_based_features_cols = model_data['rule_based_features_cols']
    print("Model and assets loaded successfully.")
except Exception as e:
    print(f"FATAL: Could not load model: {e}")
    model = None
    tfidf_vectorizer = None
    rule_based_features_cols = None

# --- Whitelist ---
WHITELIST = {
    'google.com',
    'youtube.com',
    'facebook.com',
    'github.com',
    'microsoft.com',
    'apple.com',
    'salesforce.com',
    'wikipedia.org',
    'accounts.google.com',
    'code.visualstudio.com',
    'khalsaengineering.co.in',
    'kcet.co.in',
    'anvithaclubglbajaj.netlify.app'
}


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint — useful for monitoring and uptime checks."""
    if model is None:
        return jsonify({'status': 'error', 'message': 'Model not loaded'}), 503
    return jsonify({'status': 'ok', 'model_loaded': True}), 200


@app.route('/predict', methods=['POST'])
def predict():
    # Guard: model must be loaded
    if model is None:
        return jsonify({'error': 'Model is not loaded. Check server logs.'}), 503

    data = request.get_json()
    if not data or 'url' not in data:
        return jsonify({'error': 'Invalid input. Please provide a URL in the JSON body.'}), 400

    url = data['url']
    if not isinstance(url, str) or not url.strip():
        return jsonify({'error': 'URL must be a non-empty string.'}), 400

    print(f"Received URL for prediction: {url}")

    # --- Whitelist Check ---
    try:
        processed_url = url if url.startswith('http') else 'http://' + url
        domain = urlparse(processed_url).netloc
        clean_domain = domain.replace('www.', '')

        if clean_domain in WHITELIST:
            print("URL is whitelisted.")
            return jsonify({
                'url': url,
                'status': 'Safe',
                'reason': 'Whitelisted',
                'phishing_chance': 0.0
            })
    except Exception as e:
        print(f"Whitelist check error (non-fatal): {e}")

    # --- Model Prediction ---
    try:
        rule_based_features = pd.DataFrame(
            [generate_features(url)],
            columns=rule_based_features_cols
        )
        tfidf_features = tfidf_vectorizer.transform([url])
        X_new = hstack([rule_based_features, tfidf_features])

        probability = model.predict_proba(X_new)[0, 1] * 100

        if probability > 70:
            status = "Dangerous"
        elif probability > 40:
            status = "Suspicious"
        else:
            status = "Safe"

        response = {
            'url': url,
            'status': status,
            'reason': 'Model Prediction',
            'phishing_chance': round(probability, 2)
        }
        print(f"Prediction: {response}")
        return jsonify(response)

    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': 'Could not process the URL. Server error.'}), 500


# --- Entry point (development only; gunicorn used in production) ---
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)