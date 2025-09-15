from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        url = request.form["url"]
        X = vectorizer.transform([url])
        prediction = model.predict(X)[0]
        result = "Legitimate Website ✅" if prediction == "legit" else "Phishing Website ❌"
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
