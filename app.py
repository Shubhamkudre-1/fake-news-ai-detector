from flask import Flask, request, jsonify, render_template
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    news = request.json["news"]

    vectorized = vectorizer.transform([news])
    prediction = model.predict(vectorized)[0]

    return jsonify({"prediction": prediction})

if __name__ == "__main__":
    app.run(debug=True)