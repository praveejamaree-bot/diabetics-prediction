from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model and scaler
model = joblib.load("models/diabetes_prediction_model.pkl")
scaler = joblib.load("models/scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = [
            float(request.form["ID"]),
            float(request.form["No_Pation"]),
            float(request.form["AGE"]),
            float(request.form["Urea"]),
            float(request.form["Cr"]),
            float(request.form["HbA1c"]),
            float(request.form["Chol"]),
            float(request.form["TG"]),
            float(request.form["HDL"]),
            float(request.form["LDL"]),
            float(request.form["VLDL"]),
            float(request.form["BMI"])
        ]

        features = np.array(features).reshape(1, -1)
        features = scaler.transform(features)

        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]
        print("Prediction:", prediction)

        if prediction > 0:
            result = "Diabetic"
        else:
            result = "Not Diabetic"

        confidence = max(probability) * 100

        return render_template(
            "index.html",
            prediction=result,
            confidence=round(confidence, 2)
        )

    except Exception as e:
        return render_template("index.html", prediction=str(e))


if __name__ == "__main__":
    app.run(debug=True)