from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Debug info
print("Working dir:", os.getcwd())
print("Files:", os.listdir())

# Load model
MODEL_PATH = "machine_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ machine_model.pkl not found. Train model first.")

model = joblib.load(MODEL_PATH)

print("✅ Model loaded successfully")


@app.route('/')
def home():
    return "⚙️ Machine Failure API Running"


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Features must match training order
        feature_names = [
            "metric1","metric2","metric3","metric4","metric5",
            "metric6","metric7","metric8","metric9"
        ]

        # Validate input
        for f in feature_names:
            if f not in data:
                return jsonify({"error": f"Missing field: {f}"}), 400

        # Convert to array
        x = np.array([[data[f] for f in feature_names]])

        # Predict
        prediction = model.predict(x)[0]

        return jsonify({
            "failure": int(prediction)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)