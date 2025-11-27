from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("models/best_model_iris_svm.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    X = pd.DataFrame([data])

    pred = model.predict(X)[0]

    species_map = {
        0: "Iris-setosa",
        1: "Iris-versicolor",
        2: "Iris-virginica"
    }

    return jsonify({
        "prediction": species_map[pred]
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
