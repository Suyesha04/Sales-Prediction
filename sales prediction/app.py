
from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("models/sales_prediction_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    tv = float(request.form["tv"])
    radio = float(request.form["radio"])
    newspaper = float(request.form["newspaper"])

    input_data = np.array([[tv, radio, newspaper]])

    prediction = model.predict(input_data)

    result = round(prediction[0], 2)

    return render_template(
        "index.html",
        prediction_text=f"Estimated Sales: {result} units"
    )


if __name__ == "__main__":
    app.run(debug=True)