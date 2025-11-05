from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import os

app = Flask(__name__, template_folder="templates", static_folder="static")

MODEL_PATH = "model.pkl"
model = pickle.load(open(MODEL_PATH, "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        area = float(request.form["area"])
        bedrooms = int(request.form["bedrooms"])
        bathrooms = int(request.form["bathrooms"])
        age = int(request.form["age"])
        X = np.array([[area, bedrooms, bathrooms, age]])
        prediction = model.predict(X)[0]
        return render_template("index.html", result=f"Predicted Price: ₹{prediction:,.2f}")
    except Exception as e:
        return render_template("index.html", result=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
