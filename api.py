from flask import Flask, request, jsonify
import torch
from model.model import FraudModel

app = Flask(__name__)

THRESHOLD = 0.9

model = FraudModel(input_dim=29)
model.load_state_dict(torch.load("global_model.pth", map_location=torch.device("cpu")))
model.eval()


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data or "features" not in data:
            return jsonify({"error": "Missing 'features' in request body"}), 400

        features = data["features"]

        if not isinstance(features, list):
            return jsonify({"error": "'features' must be a list"}), 400

        if len(features) != 29:
            return jsonify({"error": f"Expected 29 features, got {len(features)}"}), 400

        x = torch.tensor([features], dtype=torch.float32)

        with torch.no_grad():
            logits = model(x)
            prob = torch.sigmoid(logits).item()

        pred_class = 1 if prob > THRESHOLD else 0

        if prob >= 0.9:
            risk = "High Risk"
        elif prob >= 0.5:
            risk = "Medium Risk"
        else:
            risk = "Low Risk"

        return jsonify({
            "probability": round(prob, 6),
            "prediction": "Fraud" if pred_class == 1 else "Normal",
            "risk_level": risk,
            "threshold": THRESHOLD
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/")
def home():
    return jsonify({
        "message": "Fraud Detection API is running",
        "endpoint": "/predict"
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)