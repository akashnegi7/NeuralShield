"""
AI-Based Intrusion Detection System — Flask Backend API
Endpoints: /predict, /simulate, /history, /metrics, /health
"""

import os
import json
import uuid
import logging
import datetime
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ─────────────────────────────────────────────
# APP SETUP
# ─────────────────────────────────────────────
app = Flask(__name__,
            static_folder='../static',
            template_folder='../templates')
CORS(app)  # Allow frontend to call the API

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler('ids_api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# In-memory prediction history (replace with DB in production)
PREDICTION_HISTORY = []

# ─────────────────────────────────────────────
# LAZY MODEL LOADING
# ─────────────────────────────────────────────
_model    = None
_scaler   = None
_encoders = None
_feature_cols = None

def load_artifacts():
    """Load model, scaler, encoders lazily on first request."""
    global _model, _scaler, _encoders, _feature_cols

    if _model is not None:
        return True

    try:
        import joblib
        import tensorflow as tf

        model_path = os.path.join(os.path.dirname(__file__), '../model/ids_model.h5')
        scaler_path = os.path.join(os.path.dirname(__file__), '../model/scaler.pkl')
        enc_path    = os.path.join(os.path.dirname(__file__), '../model/encoders.pkl')
        feat_path   = os.path.join(os.path.dirname(__file__), '../model/feature_cols.json')

        if not all(os.path.exists(p) for p in [model_path, scaler_path, enc_path, feat_path]):
            logger.warning("Model artifacts not found — running in DEMO mode.")
            return False

        _model    = tf.keras.models.load_model(model_path)
        _scaler   = joblib.load(scaler_path)
        _encoders = joblib.load(enc_path)
        with open(feat_path) as f:
            _feature_cols = json.load(f)

        logger.info("✅ Model artifacts loaded successfully.")
        return True

    except Exception as e:
        logger.error(f"Model load error: {e}")
        return False


# ─────────────────────────────────────────────
# HELPER: BUILD FEATURE VECTOR
# ─────────────────────────────────────────────
CATEGORICAL_COLS = ['protocol_type', 'service', 'flag']

def build_feature_vector(data: dict) -> np.ndarray:
    """Convert JSON input dict → scaled numpy feature vector."""
    if _feature_cols is None:
        raise ValueError("Feature columns not loaded.")

    row = {}
    for col in _feature_cols:
        val = data.get(col, 0)

        if col in CATEGORICAL_COLS and _encoders:
            le = _encoders.get(col)
            if le:
                try:
                    val = int(le.transform([str(val)])[0])
                except ValueError:
                    val = 0  # unknown category → 0
        else:
            try:
                val = float(val)
            except (ValueError, TypeError):
                val = 0.0

        row[col] = val

    X = np.array([[row[c] for c in _feature_cols]], dtype=np.float32)
    X_scaled = _scaler.transform(X)
    return X_scaled


def demo_predict(data: dict) -> dict:
    """Deterministic demo prediction when model is not loaded."""
    # Use a few features to make a plausible deterministic result
    src_bytes = float(data.get('src_bytes', 0))
    flag      = str(data.get('flag', 'SF'))
    serror    = float(data.get('serror_rate', 0.0))

    score = 0.0
    if flag in ('S0', 'REJ', 'RSTO', 'RSTR'):
        score += 0.45
    if src_bytes > 50000:
        score += 0.2
    if serror > 0.5:
        score += 0.3
    score = min(score + np.random.uniform(0.02, 0.08), 0.99)

    is_attack = score >= 0.5
    return {
        'prediction': 'Attack' if is_attack else 'Normal',
        'probability': round(float(score), 4),
        'confidence': round(abs(score - 0.5) * 2, 4),
        'demo_mode': True
    }


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the frontend."""
    return send_from_directory('../templates', 'index.html')


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    model_ready = load_artifacts()
    return jsonify({
        'status': 'ok',
        'model_loaded': model_ready,
        'timestamp': datetime.datetime.utcnow().isoformat()
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    POST /predict
    Body: JSON object with NSL-KDD feature fields
    Returns: { prediction, probability, confidence, id, timestamp }
    """
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({'error': 'No JSON body received.'}), 400

        model_ready = load_artifacts()

        if model_ready:
            # Real prediction
            X = build_feature_vector(data)
            prob = float(_model.predict(X, verbose=0)[0][0])
            result = {
                'prediction':  'Attack' if prob >= 0.5 else 'Normal',
                'probability': round(prob, 4),
                'confidence':  round(abs(prob - 0.5) * 2, 4),
                'demo_mode':   False
            }
        else:
            result = demo_predict(data)

        # Attach metadata
        entry = {
            'id':          str(uuid.uuid4())[:8],
            'timestamp':   datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S'),
            'input':       {k: data.get(k) for k in
                            ['protocol_type','service','flag','src_bytes','dst_bytes','serror_rate']},
            **result
        }

        # Store in history (keep last 100)
        PREDICTION_HISTORY.insert(0, entry)
        if len(PREDICTION_HISTORY) > 100:
            PREDICTION_HISTORY.pop()

        logger.info(f"[PREDICT] {entry['prediction']} | prob={entry['probability']} | id={entry['id']}")
        return jsonify(entry), 200

    except Exception as e:
        logger.error(f"[PREDICT ERROR] {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/simulate', methods=['GET'])
def simulate():
    """
    GET /simulate
    Returns a batch of randomly simulated traffic predictions for real-time demo.
    """
    np.random.seed(None)
    n = int(request.args.get('n', 10))
    n = min(n, 50)

    results = []
    for _ in range(n):
        is_attack = np.random.random() < 0.38
        prob = (np.random.uniform(0.55, 0.98) if is_attack
                else np.random.uniform(0.02, 0.45))
        results.append({
            'id':          str(uuid.uuid4())[:8],
            'timestamp':   datetime.datetime.utcnow().strftime('%H:%M:%S'),
            'prediction':  'Attack' if is_attack else 'Normal',
            'probability': round(float(prob), 4),
            'protocol':    np.random.choice(['TCP', 'UDP', 'ICMP']),
            'src_bytes':   int(np.random.exponential(3000)),
            'dst_bytes':   int(np.random.exponential(5000)),
            'attack_type': (np.random.choice(['DoS', 'Probe', 'R2L', 'U2R'],
                                              p=[0.55, 0.25, 0.12, 0.08])
                            if is_attack else None)
        })
    return jsonify({'traffic': results, 'count': len(results)})


@app.route('/history', methods=['GET'])
def history():
    """GET /history — return last N prediction records."""
    n = int(request.args.get('n', 20))
    return jsonify({'history': PREDICTION_HISTORY[:n], 'total': len(PREDICTION_HISTORY)})


@app.route('/history', methods=['DELETE'])
def clear_history():
    """DELETE /history — clear all prediction logs."""
    PREDICTION_HISTORY.clear()
    return jsonify({'message': 'History cleared.'})


@app.route('/metrics', methods=['GET'])
def get_metrics():
    """GET /metrics — return model performance metrics."""
    metrics_path = os.path.join(os.path.dirname(__file__), '../model/metrics.json')
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
    else:
        # Demo metrics
        metrics = {
            'roc_auc': 0.9921,
            'accuracy': 0.9876,
            'train_acc': 0.9903,
            'val_acc': 0.9876,
            'epochs_run': 32,
            'demo_mode': True
        }
    return jsonify(metrics)


@app.route('/attack-dist', methods=['GET'])
def attack_distribution():
    """GET /attack-dist — return attack category distribution."""
    dist_path = os.path.join(os.path.dirname(__file__), '../model/attack_dist.json')
    if os.path.exists(dist_path):
        with open(dist_path) as f:
            dist = json.load(f)
    else:
        dist = {'Normal': 67343, 'DoS': 45927, 'Probe': 11656, 'R2L': 995, 'U2R': 52}
    return jsonify(dist)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    logger.info("🚀 Starting IDS API Server on port 5000 ...")
    app.run(host='0.0.0.0', port=5000, debug=False)
