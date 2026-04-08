from flask import Flask, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

# ✅ Load all required files safely
try:
    model = pickle.load(open("model.pkl", "rb"))
    encoder = pickle.load(open("encoder.pkl", "rb"))
    recommendation_map = pickle.load(open("recommendation.pkl", "rb"))

    print("✅ Model, encoder, and recommendation map loaded successfully")

except Exception as e:
    print("❌ Error loading files:", e)


# ✅ Home route
@app.route("/")
def home():
    return "✅ Health AI API with Recommendation System is running!"


# ✅ Prediction + Recommendation route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        # 🔍 Debug incoming data
        print("Received data:", data)

        # ✅ Required fields validation
        required_fields = [
            "fever", "cough", "fatigue", "difficulty_breathing",
            "age", "gender", "blood_pressure", "cholesterol"
        ]

        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        # ✅ Convert inputs
        fever = 1 if data["fever"] == "Yes" else 0
        cough = 1 if data["cough"] == "Yes" else 0
        fatigue = 1 if data["fatigue"] == "Yes" else 0
        breathing = 1 if data["difficulty_breathing"] == "Yes" else 0

        age = int(data["age"])
        gender = 1 if data["gender"] == "Male" else 0

        bp_map = {"Low": 0, "Normal": 1, "High": 2}
        chol_map = {"Normal": 0, "High": 1}

        # ✅ Safe mapping
        if data["blood_pressure"] not in bp_map:
            return jsonify({"error": "Invalid blood_pressure value"}), 400

        if data["cholesterol"] not in chol_map:
            return jsonify({"error": "Invalid cholesterol value"}), 400

        bp = bp_map[data["blood_pressure"]]
        cholesterol = chol_map[data["cholesterol"]]

        # ✅ Feature array (must match training order)
        features = [[
            fever,
            cough,
            fatigue,
            breathing,
            age,
            gender,
            bp,
            cholesterol
        ]]

        # ✅ Predict disease
        prediction = model.predict(features)
        disease = encoder.inverse_transform(prediction)[0]

        # ✅ Confidence score
        confidence = max(model.predict_proba(features)[0]) * 100

        # ✅ Get recommendations
        recommendation = recommendation_map.get(disease, {})

        medicine = recommendation.get("medicine", "Consult a doctor")
        precautions = recommendation.get("precautions", "Stay safe and monitor symptoms")

        # 🔹 Convert precautions to list if string
        if isinstance(precautions, str):
            precautions = [p.strip() for p in precautions.split(";")]

        # ✅ Final response
        return jsonify({
            "predicted_disease": disease,
            "confidence": round(confidence, 2),
            "medicine": medicine,
            "precautions": precautions
        })

    except Exception as e:
        print("❌ Error during prediction:", e)
        return jsonify({"error": str(e)}), 500


# ✅ Run server
if __name__ == "__main__":
    port = int(os.environ.get('PORT', 5000))
    app.run(host="0.0.0.0", port=port, debug=False)