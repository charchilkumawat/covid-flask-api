from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("logistic_model.pkl")

@app.route("/", methods=["GET"])
def home():
    return "Flask API is running successfully"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    X = np.array([[
        int(data["gender"]),
        int(data["age"]),
        int(data["fever"]),
        int(data["cough"]),
        int(data["city"])
    ]])

    prediction = model.predict(X)[0]   # "Yes" or "No"

    return jsonify({
        "has_covid": prediction   # ❌ int() हटाया
    })

if __name__ == "__main__":
    app.run(debug=True)
