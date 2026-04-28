import base64
import requests
from flask import Flask, render_template, request


app = Flask(__name__)

MODEL_URL = "http://model:5000/predictions"


def format_label(label):
    return label.replace("_", " ").title()


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        file = request.files.get("image")

        if not file or file.filename == "":
            error = "Please choose an image file before clicking the button."
            return render_template("index.html", result=result, error=error)

        image_bytes = file.read()
        encoded_image = base64.b64encode(image_bytes).decode("utf-8")
        data_uri = f"data:image/jpeg;base64,{encoded_image}"

        try:
            response = requests.post(
                MODEL_URL,
                json={
                    "input": {
                        "image": data_uri
                    }
                },
                timeout=120
            )

            response.raise_for_status()
            prediction = response.json()
            output = prediction.get("output", {})

            predicted_cat_kind = output.get("predicted_cat_kind", "Unknown")
            confidence = output.get("confidence", 0)
            all_scores = output.get("all_cat_scores", {})

            sorted_scores = sorted(
                all_scores.items(),
                key=lambda item: item[1],
                reverse=True
            )

            result = {
                "predicted_cat_kind": format_label(predicted_cat_kind),
                "confidence_percent": round(confidence * 100, 2),
                "scores": [
                    {
                        "label": format_label(label),
                        "percent": round(score * 100, 2)
                    }
                    for label, score in sorted_scores
                ]
            }

        except Exception as e:
            error = f"Prediction failed. Please try again. Details: {e}"

    return render_template("index.html", result=result, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
