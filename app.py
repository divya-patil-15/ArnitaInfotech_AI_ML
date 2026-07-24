from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load Pipeline Model
model = joblib.load("customer_churn_pipeline.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:

        data = {
            "gender": request.form.get("gender"),
            "SeniorCitizen": int(request.form.get("SeniorCitizen")),
            "Partner": request.form.get("Partner"),
            "Dependents": request.form.get("Dependents"),
            "tenure": float(request.form.get("tenure")),
            "PhoneService": request.form.get("PhoneService"),
            "PaperlessBilling": request.form.get("PaperlessBilling"),
            "MonthlyCharges": float(request.form.get("MonthlyCharges")),
            "TotalCharges": float(request.form.get("TotalCharges")),
            "MultipleLines": request.form.get("MultipleLines"),
            "InternetService": request.form.get("InternetService"),
            "OnlineSecurity": request.form.get("OnlineSecurity"),
            "OnlineBackup": request.form.get("OnlineBackup"),
            "DeviceProtection": request.form.get("DeviceProtection"),
            "TechSupport": request.form.get("TechSupport"),
            "StreamingTV": request.form.get("StreamingTV"),
            "StreamingMovies": request.form.get("StreamingMovies"),
            "Contract": request.form.get("Contract"),
            "PaymentMethod": request.form.get("PaymentMethod")
        }

        input_df = pd.DataFrame([data])

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

        if prediction == 1:
            result = "Customer is likely to Churn"
            color = "danger"
        else:
            result = "Customer is likely to Stay"
            color = "success"

        return render_template(
            "result.html",
            prediction=result,
            probability=round(probability * 100, 2),
            color=color,
            customer=data
        )

    except Exception as e:
        return f"Error: {e}"


if __name__ == "__main__":
    app.run(debug=True)